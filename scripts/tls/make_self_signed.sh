#!/usr/bin/env bash
# make_self_signed.sh: a self-signed TLS certificate for Cropwright's nginx.
#
# Usage: make_self_signed.sh [--ca CA_DIR] OUT_DIR NAME [NAME...]
#   --ca CA_DIR  sign the certificate with a local certificate authority kept in CA_DIR (ca.pem and ca.key,
#                made on the first run and reused after): each device trusts ca.pem once and a certificate
#                issued later (a new address, the 825 days ending) needs nothing more on the device. Only
#                ca.pem leaves this computer; ca.key (mode 600) never does.
#   NAME   a host name or an IP address people will type to reach Cropwright. `localhost` and
#          127.0.0.1 are always added, because with a certificate the port speaks https only and the
#          owner opens https://localhost:<port> on the host itself.
# Writes OUT_DIR/fullchain.pem and OUT_DIR/privkey.pem, the names the cropwright service mounts
# (docker-compose.yml: ${OP_SECRETS_DIR}/tls -> /run/secrets/op_tls). Refuses to overwrite either.
#
# What it makes: an ECDSA P-256 key and a certificate (signed by the local authority with --ca) valid 825 days (the longest Apple platforms accept
# for a certificate that is not from a public authority), with subjectAltName, basicConstraints CA:FALSE,
# keyUsage digitalSignature and extendedKeyUsage serverAuth. Browsers warn once about it until the
# authority is trusted; it is not trusted by anyone else, so the installer leaves OP_TLS_HSTS false for it.
#   openssl req -x509: https://docs.openssl.org/3.0/man1/openssl-req/
#
# The files are mode 644 in the folder you give: the container's nginx runs as uid 101 and reads them
# through a directory bind mount, where the host's modes apply. Put the folder where only you may enter
# the parent (secrets/ is 700).
# Exit: 0 written, 1 failed or would overwrite, 2 usage.
set -euo pipefail

DAYS=825
CA_DAYS=3650 # installed on devices by hand, so long-lived

usage() {
    echo "usage: ${0##*/} OUT_DIR NAME [NAME...]" >&2
    exit 2
}

ca_dir=""
if [[ "${1:-}" == --ca ]]; then
    [[ $# -ge 2 ]] || usage
    ca_dir="$2"
    shift 2
fi
[[ $# -ge 2 ]] || usage
out="$1"
shift
[[ -d "$out" ]] || {
    echo "${0##*/}: ${out} is not a folder" >&2; exit 1
}

# A host name (letters, digits, dots, hyphens; labels not starting or ending with a hyphen) or an
# address (IPv4 dotted quad, IPv6 hex groups). Nothing else may reach the openssl argument.
dns_re='^[A-Za-z0-9]([A-Za-z0-9-]*[A-Za-z0-9])?(\.[A-Za-z0-9]([A-Za-z0-9-]*[A-Za-z0-9])?)*$'
ipv4_re='^[0-9]{1,3}(\.[0-9]{1,3}){3}$'
ipv6_re='^[0-9A-Fa-f:]*:[0-9A-Fa-f:]*$'

declare -a sans=()
cn=""
for name in "$@" localhost 127.0.0.1; do
    if [[ "$name" =~ $ipv4_re || "$name" =~ $ipv6_re ]]; then
        entry="IP:${name}"
    elif [[ "$name" =~ $dns_re ]]; then
        entry="DNS:${name}"
    else
        echo "${0##*/}: '${name}' is neither a host name nor an IP address" >&2
        exit 1
    fi
    [[ " ${sans[*]-} " == *" ${entry} "* ]] || sans+=("$entry")
    [[ -n "$cn" ]] || cn="$name"
done

for file in fullchain.pem privkey.pem; do
    [[ ! -e "${out}/${file}" ]] || {
        echo "${0##*/}: ${out}/${file} is already there; remove it first" >&2; exit 1
    }
done

command -v openssl > /dev/null 2>&1 || {
    echo "${0##*/}: openssl is required" >&2; exit 1
}
tmp="$(mktemp -d "${out}/.selfsigned.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT

san_list="$(
    IFS=,
    echo "${sans[*]}"
)"
leaf_ext=(-addext "subjectAltName=${san_list}" -addext "basicConstraints=critical,CA:FALSE"
    -addext "keyUsage=critical,digitalSignature" -addext "extendedKeyUsage=serverAuth")
if [[ -z "$ca_dir" ]]; then
    openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -days "$DAYS" \
        -subj "/CN=${cn}" "${leaf_ext[@]}" \
        -keyout "${tmp}/privkey.pem" -out "${tmp}/fullchain.pem" 2> /dev/null
else
    [[ -d "$ca_dir" ]] || {
        echo "${0##*/}: ${ca_dir} is not a folder" >&2; exit 1
    }
    if [[ ! -e "${ca_dir}/ca.pem" ]]; then
        [[ ! -e "${ca_dir}/ca.key" ]] || {
            echo "${0##*/}: ${ca_dir}/ca.key is there without ca.pem; remove it first" >&2; exit 1
        }
        (
            umask 077
            openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -days "$CA_DAYS" \
                -subj "/CN=OpenProcessor local CA" \
                -addext "basicConstraints=critical,CA:TRUE,pathlen:0" \
                -addext "keyUsage=critical,keyCertSign,cRLSign" \
                -keyout "${tmp}/ca.key" -out "${tmp}/ca.pem" 2> /dev/null
        )
        chmod 600 "${tmp}/ca.key"
        chmod 644 "${tmp}/ca.pem"
        mv "${tmp}/ca.key" "${tmp}/ca.pem" "${ca_dir}/"
    fi
    [[ -s "${ca_dir}/ca.key" ]] || {
        echo "${0##*/}: ${ca_dir}/ca.key is missing" >&2; exit 1
    }
    openssl req -new -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -subj "/CN=${cn}" \
        -keyout "${tmp}/privkey.pem" -out "${tmp}/leaf.csr" 2> /dev/null
    printf '%s\n' "subjectAltName=${san_list}" "basicConstraints=critical,CA:FALSE" \
        "keyUsage=critical,digitalSignature" "extendedKeyUsage=serverAuth" > "${tmp}/leaf.ext"
    openssl x509 -req -in "${tmp}/leaf.csr" -CA "${ca_dir}/ca.pem" -CAkey "${ca_dir}/ca.key" -CAcreateserial \
        -CAserial "${tmp}/ca.srl" -days "$DAYS" -extfile "${tmp}/leaf.ext" -out "${tmp}/fullchain.pem" 2> /dev/null
fi

chmod 644 "${tmp}/privkey.pem" "${tmp}/fullchain.pem"
mv "${tmp}/fullchain.pem" "${tmp}/privkey.pem" "${out}/"
echo "wrote ${out}/fullchain.pem and ${out}/privkey.pem (valid ${DAYS} days: ${san_list})"
