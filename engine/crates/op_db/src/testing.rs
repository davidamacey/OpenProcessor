//! The test harness of the database tier (cargo feature `db`; Docker is needed).
//!
//! [`TestDatabase::start`] starts PostgreSQL with testcontainers-modules 0.15.0
//! (<https://docs.rs/testcontainers-modules/0.15.0/testcontainers_modules/postgres/>), creates the
//! two roles of `src/db/roles.py` (the owner with `BYPASSRLS`, the application role without), loads
//! `engine/crates/op_db/schema/head.sql` and re-applies the application role's grants. The dump must
//! be at the schema head: Rust cannot apply the Alembic (Python) migrations, so after every migration
//! it is regenerated with `scripts/codegen/dump_schema.py`, and the offline test
//! `tests/codegen/test_schema_dump_at_head.py` fails while its first line names an older revision.
//!
//! [`TestDatabase::start_with_tls`] starts the same server with `ssl=on` and a certificate the
//! test supplies, so the pool, the listener and the session lock can be shown to connect under
//! `verify-full` (and to be refused under a wrong CA). The harness's own raw connections negotiate
//! TLS like any other client (`prefer`, certificate not checked: they only seed and read back).
//!
//! The application role is a different role from the table owner and has no `BYPASSRLS`, so a test
//! through [`TestDatabase::pool`] meets row-level security exactly as the server does.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use op_config::Env;
use testcontainers_modules::postgres::Postgres;
use testcontainers_modules::testcontainers::runners::AsyncRunner;
use testcontainers_modules::testcontainers::{ContainerAsync, CopyTargetOptions, ImageExt};

/// A raw connection, as the table owner or the superuser: for seeding and read-back in tests.
pub use tokio_postgres::Client as RawClient;

use crate::pool::{Pool, PoolSpec, Profile};
use crate::settings::{DbSettings, SslMode};
use crate::statement::Statement;
use crate::tls;

/// The image the stack runs: the product's own PostgreSQL 18 (`docker/postgres`: the pinned pgvector
/// image plus `VectorChord`), built locally under the tag the Python test fixture builds
/// (`tests/fixtures/postgres.py`, `ensure_postgres_image`; `make postgres-image` builds it too).
const POSTGRES_IMAGE: &str = "openprocessor-postgres";
const POSTGRES_TAG: &str = "test";
const SUPER_PASSWORD: &str = "postgres";
const ROLE_PASSWORD: &str = "op-test-password";

/// The certificate and private key (PEM) a TLS-enabled test server presents.
#[derive(Debug, Clone)]
pub struct ServerTls {
    /// The certificate, with any intermediates; its alternative names must include `127.0.0.1`.
    pub cert_pem: String,
    /// Its private key.
    pub key_pem: String,
}

/// Where the certificate files are put in the container before the server starts.
const TLS_SOURCE_DIR: &str = "/op-tls-source";
/// The server's own copy, owned by `postgres` with a private key at mode 0600: the server
/// refuses a key that is group- or world-readable or that it does not own
/// (<https://www.postgresql.org/docs/18/ssl-tcp.html>).
const TLS_DIR: &str = "/var/lib/postgresql/op-tls";

/// The command of a server with TLS. The image's entrypoint runs a command that is not `postgres`
/// as it is, so this script installs the key and certificate with the right owner and mode and
/// then calls the image's entrypoint itself.
fn tls_start_script() -> String {
    format!(
        "install -d -m 700 -o postgres -g postgres {TLS_DIR} \
         && install -m 600 -o postgres -g postgres {TLS_SOURCE_DIR}/server.key {TLS_DIR}/server.key \
         && install -m 644 -o postgres -g postgres {TLS_SOURCE_DIR}/server.crt {TLS_DIR}/server.crt \
         && exec docker-entrypoint.sh postgres -c fsync=off -c ssl=on \
            -c ssl_cert_file={TLS_DIR}/server.crt -c ssl_key_file={TLS_DIR}/server.key"
    )
}

async fn start_container(tls: Option<&ServerTls>) -> (ContainerAsync<Postgres>, u16) {
    let image = Postgres::default()
        .with_host_auth()
        .with_name(POSTGRES_IMAGE)
        .with_tag(POSTGRES_TAG);
    let container = match tls {
        None => image.start().await,
        Some(tls) => {
            image
                .with_copy_to(
                    CopyTargetOptions::new(format!("{TLS_SOURCE_DIR}/server.key")).with_mode(0o600),
                    tls.key_pem.clone().into_bytes(),
                )
                .with_copy_to(
                    format!("{TLS_SOURCE_DIR}/server.crt"),
                    tls.cert_pem.clone().into_bytes(),
                )
                .with_cmd(["/bin/sh".to_owned(), "-c".to_owned(), tls_start_script()])
                .start()
                .await
        }
    }
    .unwrap_or_else(|e| panic!("cannot start the PostgreSQL container (is Docker up?): {e}"));
    let port = container
        .get_host_port_ipv4(5432)
        .await
        .unwrap_or_else(|e| panic!("the container has no port 5432: {e}"));
    (container, port)
}

/// A PostgreSQL container with the schema loaded.
pub struct TestDatabase {
    _container: ContainerAsync<Postgres>,
    settings: DbSettings,
    port: u16,
    password_file: PathBuf,
}

impl Drop for TestDatabase {
    fn drop(&mut self) {
        drop(fs::remove_file(&self.password_file));
    }
}

fn manifest_dir() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// The dump split for the two roles that load it: the extension statements (and the schemas outside
/// `public` they install into) for the superuser, the rest, without the psql meta-commands
/// (`\restrict`, `\unrestrict`) `pg_dump` 18 writes and without `CREATE SCHEMA public` (the
/// container already has it), for the table owner.
///
/// Production's bootstrap installs every extension as the superuser (`src/db/roles.py`), and an
/// extension that is not "trusted" (`vector`, `vchord`, `pg_stat_statements`) is refused to anyone
/// else (<https://www.postgresql.org/docs/18/sql-createextension.html>). The extension's own schema
/// is created by the superuser first, as in production, where `stats` is the superuser's.
struct SplitDump {
    extensions: String,
    owner: String,
}

fn extension_schema(line: &str) -> Option<&str> {
    let rest = line.strip_prefix("CREATE EXTENSION ")?;
    rest.split_once(" WITH SCHEMA ")
        .map(|(_, schema)| schema.trim_end_matches(';'))
}

fn split_dump(dump: &str) -> SplitDump {
    let extension_schemas: Vec<&str> = dump
        .lines()
        .filter_map(extension_schema)
        .filter(|schema| *schema != "public")
        .collect();
    let mut extensions: Vec<String> = extension_schemas
        .iter()
        .map(|schema| format!("CREATE SCHEMA {schema};"))
        .collect();
    let mut owner = Vec::new();
    for line in dump.lines() {
        if line.starts_with("CREATE EXTENSION ") || line.starts_with("COMMENT ON EXTENSION ") {
            extensions.push(line.to_owned());
        } else if !line.starts_with('\\')
            && line != "CREATE SCHEMA public;"
            && !extension_schemas
                .iter()
                .any(|schema| line == format!("CREATE SCHEMA {schema};"))
        {
            owner.push(line);
        }
    }
    SplitDump {
        extensions: extensions.join("\n"),
        owner: owner.join("\n"),
    }
}

/// What the server said, not the bare `db error` that `tokio_postgres::Error` displays.
fn describe(e: &tokio_postgres::Error) -> String {
    e.as_db_error().map_or_else(
        || e.to_string(),
        |d| {
            format!(
                "{}: {} (detail: {:?}, where: {:?})",
                d.code().code(),
                d.message(),
                d.detail(),
                d.where_()
            )
        },
    )
}

async fn connect(port: u16, user: &str, password: &str) -> RawClient {
    let mut config = tokio_postgres::Config::new();
    config
        .host("127.0.0.1")
        .port(port)
        .user(user)
        .password(password)
        .dbname("postgres");
    let tls = tls::connector(SslMode::Prefer, None)
        .unwrap_or_else(|e| panic!("the test TLS connector cannot be built: {e}"));
    let (client, connection) = config
        .connect(tls)
        .await
        .unwrap_or_else(|e| panic!("cannot connect to the test database as {user}: {e}"));
    tokio::spawn(connection);
    client
}

impl TestDatabase {
    /// Start the container and load the schema.
    ///
    /// # Panics
    ///
    /// With a message that says what to do when `engine/crates/op_db/schema/head.sql` is missing (the
    /// coordinator generates it with `scripts/codegen/dump_schema.py`), when Docker is not
    /// reachable, or when the dump or a newer migration does not load.
    pub async fn start() -> Self {
        Self::start_with(None).await
    }

    /// Start the container with TLS on: the server presents `tls`'s certificate. The settings
    /// still say `disable`; a test copies them and sets `ssl_mode` and `ssl_root_cert`.
    ///
    /// # Panics
    ///
    /// As [`Self::start`], and when the server does not come up with the certificate.
    pub async fn start_with_tls(tls: &ServerTls) -> Self {
        Self::start_with(Some(tls)).await
    }

    async fn start_with(tls: Option<&ServerTls>) -> Self {
        let head = manifest_dir().join("schema/head.sql");
        let dump = fs::read_to_string(&head).unwrap_or_else(|_| {
            panic!(
                "{} is missing: the database tier loads the schema dump that \
                 `python3 scripts/codegen/dump_schema.py` writes from a migrated database; run it \
                 (the sweep does) before these tests",
                head.display()
            )
        });
        let (container, port) = start_container(tls).await;

        let superuser = connect(port, "postgres", SUPER_PASSWORD).await;
        superuser
            .batch_execute(&roles_sql())
            .await
            .unwrap_or_else(|e| panic!("cannot create the roles: {}", describe(&e)));
        let owner = connect(port, "op_owner", ROLE_PASSWORD).await;
        // The superuser installs the extensions (and the schema of any outside `public`), the owner
        // loads the rest and may create the `vec` and `txt` schemas (CREATE on the database, taken
        // back below).
        let SplitDump {
            extensions,
            owner: owner_sql,
        } = split_dump(&dump);
        superuser
            .batch_execute(&format!(
                "{extensions}\nGRANT CREATE ON DATABASE postgres TO op_owner"
            ))
            .await
            .unwrap_or_else(|e| panic!("cannot install the extensions: {}", describe(&e)));
        owner
            .batch_execute(&owner_sql)
            .await
            .unwrap_or_else(|e| panic!("{} does not load: {}", head.display(), describe(&e)));
        // pg_dump ends its preamble with `set_config('search_path', '', false)`, a session setting.
        owner
            .batch_execute("RESET search_path")
            .await
            .unwrap_or_else(|e| panic!("cannot reset the search path: {}", describe(&e)));
        superuser
            .batch_execute("REVOKE CREATE ON DATABASE postgres FROM op_owner")
            .await
            .unwrap_or_else(|e| panic!("cannot take CREATE back from the owner: {}", describe(&e)));
        owner.batch_execute(GRANTS_SQL).await.unwrap_or_else(|e| {
            panic!(
                "cannot grant the application role its rights: {}",
                describe(&e)
            )
        });

        static NEXT: AtomicU32 = AtomicU32::new(0);
        let password_file = std::env::temp_dir().join(format!(
            "op_db_testing_{}_{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::write(&password_file, ROLE_PASSWORD)
            .unwrap_or_else(|e| panic!("cannot write the password file: {e}"));
        let env = Env::from_pairs([
            ("OP_DB_HOST", "127.0.0.1".to_owned()),
            ("OP_DB_PORT", port.to_string()),
            ("OP_DB_NAME", "postgres".to_owned()),
            ("OP_DB_SSLMODE", "disable".to_owned()),
            (
                "OP_DB_APP_PASSWORD_FILE",
                password_file.display().to_string(),
            ),
        ]);
        let settings = DbSettings::from_env(&env)
            .unwrap_or_else(|e| panic!("the test settings are not valid: {e}"));
        Self {
            _container: container,
            settings,
            port,
            password_file,
        }
    }

    /// The settings of the application role on this database (for a `Pool` or a `Listener`).
    #[must_use]
    pub fn settings(&self) -> &DbSettings {
        &self.settings
    }

    /// A pool of the application role: row-level security applies.
    ///
    /// # Panics
    ///
    /// When the pool cannot connect.
    pub async fn pool(&self, profile: Profile, max_size: usize) -> Pool {
        Pool::connect(
            &self.settings,
            PoolSpec {
                application_name: "op-db-test".to_owned(),
                max_size,
                profile,
            },
        )
        .await
        .unwrap_or_else(|e| panic!("the test pool cannot connect: {e}"))
    }

    /// A connection as the table owner, which bypasses row-level security: for seeding rows and
    /// for reading them back past a scope.
    pub async fn owner(&self) -> RawClient {
        connect(self.port, "op_owner", ROLE_PASSWORD).await
    }

    /// A connection as the superuser: for what only it may do (closing other sessions with
    /// `pg_terminate_backend`, switching a role's `LOGIN` off to hold an outage open).
    pub async fn superuser(&self) -> RawClient {
        connect(self.port, "postgres", SUPER_PASSWORD).await
    }

    /// Prepare every statement against the loaded schema, as the application role.
    ///
    /// # Panics
    ///
    /// Naming the first statement the database refuses to prepare.
    pub async fn prepare_all(&self, statements: &[Statement]) {
        let client = connect(self.port, "op_app", ROLE_PASSWORD).await;
        for statement in statements {
            if let Err(e) = client.prepare(statement.sql).await {
                panic!(
                    "statement `{}` does not prepare: {}",
                    statement.name,
                    describe(&e)
                );
            }
        }
    }
}

fn roles_sql() -> String {
    format!(
        "CREATE ROLE op_owner LOGIN PASSWORD '{ROLE_PASSWORD}' NOSUPERUSER NOCREATEDB NOCREATEROLE BYPASSRLS;\n\
         CREATE ROLE op_app LOGIN PASSWORD '{ROLE_PASSWORD}' NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS;\n\
         ALTER ROLE op_app SET idle_in_transaction_session_timeout = '60s';\n\
         ALTER ROLE op_app SET statement_timeout = '30s';\n\
         ALTER ROLE op_app SET lock_timeout = '5s';\n\
         ALTER ROLE op_app SET timezone = 'UTC';\n\
         ALTER SCHEMA public OWNER TO op_owner;\n\
         GRANT CONNECT ON DATABASE postgres TO op_app;\n"
    )
}

/// `apply_grants` of `src/db/roles.py`.
const GRANTS_SQL: &str = "\
GRANT USAGE ON SCHEMA public TO op_app;\n\
GRANT USAGE ON SCHEMA vec TO op_app;\n\
GRANT USAGE ON SCHEMA txt TO op_app;\n\
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO op_app;\n\
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO op_app;\n\
GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public TO op_app;\n\
REVOKE INSERT, UPDATE, DELETE ON alembic_version FROM op_app;\n";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_owner_loses_psql_meta_commands_and_the_public_schema_creation() {
        let dump = "-- alembic revision: 0009_x\n\\restrict abc\nSET x = 1;\nCREATE SCHEMA public;\nCREATE TABLE t ();\n\\unrestrict abc\n";
        let split = split_dump(dump);
        assert_eq!(
            split.owner,
            "-- alembic revision: 0009_x\nSET x = 1;\nCREATE TABLE t ();"
        );
        assert_eq!(split.extensions, "");
    }

    #[test]
    fn every_extension_statement_goes_to_the_superuser_with_its_own_schema() {
        let dump = "CREATE SCHEMA stats;\nCREATE SCHEMA vec;\nCREATE EXTENSION IF NOT EXISTS pg_stat_statements WITH SCHEMA stats;\nCOMMENT ON EXTENSION pg_stat_statements IS 't';\nCREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;\nCREATE TABLE t ();\n";
        let split = split_dump(dump);
        assert_eq!(
            split.extensions,
            "CREATE SCHEMA stats;\nCREATE EXTENSION IF NOT EXISTS pg_stat_statements WITH SCHEMA stats;\nCOMMENT ON EXTENSION pg_stat_statements IS 't';\nCREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;"
        );
        assert_eq!(split.owner, "CREATE SCHEMA vec;\nCREATE TABLE t ();");
    }
}
