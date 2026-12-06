"""A fake cloud box for the first-boot and banner tests: commands on PATH that record their calls.

No network, Docker or root is used. The fake installer stands in for `setup-openprocessor.sh`: it
records its arguments, makes `<dir>/openprocessor` and `.env`, and prints a setup link the way the real
one does, so the tests can prove the link never reaches the log.
"""

from __future__ import annotations

import stat
import subprocess
from dataclasses import dataclass
from typing import TYPE_CHECKING

from deploy._helm import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path


CLOUD = REPO_ROOT / 'deploy' / 'cloud'
TOKEN = 'SECRETTOKEN123abc'

_FAKES = {
    'nvidia-smi': 'if [[ "${FAKE_GPU:-1}" == 1 ]]; then echo "GPU 0: NVIDIA L4 (UUID: GPU-x)"; fi\n',
    'docker': (
        'echo "docker $*" >> "$FAKE_LOG"\n'
        'case "$1" in\n'
        '    compose) [[ "${FAKE_DOCKER:-1}" == 1 ]] ;;\n'
        '    info) [[ "${FAKE_NVIDIA_RUNTIME:-1}" == 1 ]] && echo "Runtimes: nvidia runc" ;;\n'
        'esac\n'
    ),
    'apt-get': 'echo "apt-get $*" >> "$FAKE_LOG"\n',
    'systemctl': 'echo "systemctl $*" >> "$FAKE_LOG"\n',
    'nvidia-ctk': 'echo "nvidia-ctk $*" >> "$FAKE_LOG"\n',
    'dpkg': 'echo amd64\n',
    'gpg': 'cat > "${@: -1}"\n',
    'install': 'echo "install $*" >> "$FAKE_LOG"; mkdir -p "${@: -1}"\n',
    'ip': 'echo "1.1.1.1 via 10.0.0.1 dev eth0 src 10.0.0.7 uid 0"\n',
    'curl': (
        'url="${@: -1}"\n'
        'case "$url" in\n'
        '    */setup-openprocessor.sh) echo "curl installer $url" >> "$FAKE_LOG"; cat "$FAKE_INSTALLER" ;;\n'
        '    */latest/api/token) [[ -n "${FAKE_IMDS_IP:-}" ]] && echo tok || exit 22 ;;\n'
        '    */meta-data/public-ipv4) echo "$FAKE_IMDS_IP" ;;\n'
        '    */metadata/v1/interfaces/public/0/ipv4/address) [[ -n "${FAKE_DO_IP:-}" ]] && echo "$FAKE_DO_IP" || exit 22 ;;\n'
        '    */curation/auth/status) echo "{\\"setup_required\\":${FAKE_SETUP_REQUIRED:-true}}" ;;\n'
        '    *) echo "curl $*" >> "$FAKE_LOG"; if [[ "$*" == *" -o "* ]]; then : > "${@: -1}"; fi ;;\n'
        'esac\n'
    ),
}

_INSTALLER = f"""#!/bin/bash
# The stand-in installer: records its arguments and prints a setup link like the real one.
echo "installer $*" >> "$FAKE_LOG"
dir=""
while [[ $# -gt 0 ]]; do [[ "$1" == --dir ]] && dir="$2"; shift; done
mkdir -p "$dir"
echo "OP_CROPWRIGHT_PORT=5184" > "$dir/.env"
cat > "$dir/openprocessor" << 'CLI'
#!/bin/bash
echo "openprocessor $*" >> "$FAKE_LOG"
if [[ "$1 $2" == "user setup-link" ]]; then
    echo "Setup link (valid 72 hours):"
    echo "https://10.0.0.7:5184/setup/{TOKEN}"
fi
CLI
chmod +x "$dir/openprocessor"
echo "Set up the install owner: https://10.0.0.7:5184/setup/{TOKEN}"
exit "${{FAKE_INSTALLER_RC:-0}}"
"""


@dataclass
class Box:
    root: Path
    env: dict[str, str]
    result: subprocess.CompletedProcess[str] | None = None

    @property
    def state(self) -> Path:
        return self.root / 'state'

    @property
    def log(self) -> list[str]:
        path = self.root / 'calls.log'
        return path.read_text().splitlines() if path.exists() else []

    def run(self, script: Path, **extra: str) -> subprocess.CompletedProcess[str]:
        env = {**self.env, **extra}
        return subprocess.run(
            ['/bin/bash', str(script)],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
            check=False,
        )


def make_box(tmp_path: Path, conf: str = 'OP_VERSION=v0.6.0\nOP_FOOTPRINT=auto\n') -> Box:
    """A box under `tmp_path`; `conf` is cloud.env (the install folder is added to it)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    conf += f'OP_INSTALL_DIR={tmp_path}/opt\n'
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    for name, body in _FAKES.items():
        path = bin_dir / name
        path.write_text('#!/bin/bash\n' + body)
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    installer = tmp_path / 'installer.sh'
    installer.write_text(_INSTALLER)
    (tmp_path / 'etc').mkdir()
    (tmp_path / 'etc' / 'cloud.env').write_text(conf)
    licences = tmp_path / 'etc' / 'model-licences.tsv'
    licences.write_text((CLOUD / 'model-licences.tsv').read_text())
    # Real coreutils and bash, but only the fakes shadow the cloud commands.
    search_path = f'{bin_dir}:/usr/bin:/bin'
    env = {
        'PATH': search_path,
        'HOME': str(tmp_path),
        'FAKE_LOG': str(tmp_path / 'calls.log'),
        'FAKE_INSTALLER': str(installer),
        'OP_CLOUD_CONF': str(tmp_path / 'etc' / 'cloud.env'),
        'OP_CLOUD_STATE_DIR': str(tmp_path / 'state'),
        'OP_CLOUD_DOC_DIR': str(tmp_path / 'doc'),
        'OP_CLOUD_LICENCES': str(licences),
        'OP_CLOUD_APT_DIR': str(tmp_path / 'apt'),
        'OP_CLOUD_KEYRINGS_DIR': str(tmp_path / 'keyrings'),
    }
    return Box(tmp_path, env)


def is_private(path: Path) -> bool:
    return not (path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO))
