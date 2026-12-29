//! The calls by client, on `/metrics`. Every label is of a closed list: a client's name comes from the
//! clients file and never from what a caller sent, the method from the door's table.

use std::sync::{Arc, OnceLock};

use prometheus_client::collector::Collector;
use prometheus_client::encoding::{DescriptorEncoder, EncodeLabelSet, EncodeMetric};
use prometheus_client::metrics::MetricType;
use prometheus_client::metrics::counter::Counter;
use prometheus_client::metrics::family::Family;
use prometheus_client::metrics::gauge::ConstGauge;
use prometheus_client::registry::Registry;

use super::{Table, now};

/// The label of a caller that is no client of the file.
const UNKNOWN: &str = "unknown";

/// What the door did with a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Outcome {
    /// It went in.
    Accepted,
    /// Its client is at its own limit of calls in flight.
    Busy,
    /// No secret, a wrong one, a class or a method the client may not have, or no such method.
    Refused,
}

impl Outcome {
    const fn word(self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::Busy => "busy",
            Self::Refused => "refused",
        }
    }
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct ByCall {
    client: String,
    method: &'static str,
    outcome: &'static str,
}

/// The door's series (`op_frame_engine_client_*`).
#[derive(Clone, Default)]
pub struct DoorMetrics {
    calls: Family<ByCall, Counter>,
    /// Where a scrape reads the clients and their calls in flight; set by the door.
    clients: Arc<OnceLock<Table>>,
}

impl std::fmt::Debug for DoorMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DoorMetrics").finish_non_exhaustive()
    }
}

impl DoorMetrics {
    pub(crate) fn register(&self, registry: &mut Registry) {
        registry.register(
            "op_frame_engine_client_calls",
            "Calls at the engine's door, by client, method and outcome (accepted, busy: the client is \
             at its own limit of calls in flight, or refused); a caller that did not sign in is unknown",
            self.calls.clone(),
        );
        registry.register_collector(Box::new(InFlight(Arc::clone(&self.clients))));
    }

    /// The table whose clients the scrape shows; the process has one door, so the first one stays.
    pub(super) fn watch(&self, table: &Table) {
        let _ = self.clients.set(Arc::clone(table));
    }

    /// Counts one call. `client` is a name of the table, or `None` for a caller that is none of it.
    pub(super) fn count(&self, client: Option<&str>, method: &'static str, outcome: Outcome) {
        self.calls
            .get_or_create(&ByCall {
                client: client.unwrap_or(UNKNOWN).to_owned(),
                method,
                outcome: outcome.word(),
            })
            .inc();
    }
}

/// Each client's calls in flight, read at each scrape from the counters the door admits by.
struct InFlight(Arc<OnceLock<Table>>);

impl std::fmt::Debug for InFlight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InFlight")
    }
}

impl Collector for InFlight {
    fn encode(&self, mut encoder: DescriptorEncoder) -> Result<(), std::fmt::Error> {
        let Some(table) = self.0.get() else {
            return Ok(());
        };
        let mut family = encoder.encode_descriptor(
            "op_frame_engine_client_in_flight",
            "Calls of each client in flight at the engine's door.",
            None,
            MetricType::Gauge,
        )?;
        for (client, held) in now(table).in_flight() {
            ConstGauge::new(i64::from(held))
                .encode(family.encode_family(&[("client", client)])?)?;
        }
        Ok(())
    }
}
