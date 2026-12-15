#!/bin/bash
# =============================================================================
# The NAS backup place (OP_BACKUP_NAS_DIR)
# =============================================================================
# OP_BACKUP_NAS_DIR in .env names the host folder of a mounted NAS share; deploy/compose/docker-compose.backup-nas.yml
# mounts it into `backup-worker` at /backup/nas. A share that is not mounted leaves an EMPTY folder on the
# install's own disk, and a repository made there would silently fill that disk and protect nothing. So
# every start and `backup target add` goes through this library, which fails closed:
#   backup_nas_value ENV_FILE        the OP_BACKUP_NAS_DIR line of the .env (last one wins), else empty
#   backup_nas_require_mounted DIR [INSTALL_DIR]
#                                    0 only when DIR is an absolute folder on a mount of its own: not the
#                                    root filesystem and not the mount the install lives on
#   backup_nas_prepare PROJECT_DIR   the start-time check of the install's .env (nothing set: 0)
# findmnt (util-linux) names the mount a path is on: https://man7.org/linux/man-pages/man8/findmnt.8.html
# Needs log_error (colors.sh or the installer's own).

# backup_nas_value [ENV_FILE]
backup_nas_value() {
    local file="${1:-${PROJECT_DIR:-.}/.env}"
    [[ -f "$file" ]] || return 0
    awk '{ i = index($0, "=") } i > 1 && substr($0, 1, i - 1) == "OP_BACKUP_NAS_DIR" { v = substr($0, i + 1) } END { print v }' "$file"
}

# _backup_nas_mount_of PATH: the mount point PATH lies on, empty when findmnt cannot say.
_backup_nas_mount_of() {
    findmnt -n -o TARGET --target "$1" 2> /dev/null | head -n1
}

# backup_nas_require_mounted DIR [INSTALL_DIR]
backup_nas_require_mounted() {
    local dir="$1" install="${2:-${PROJECT_DIR:-.}}" mount install_mount
    if [[ "$dir" != /* ]]; then
        log_error "OP_BACKUP_NAS_DIR=${dir} is not an absolute path"
        return 1
    fi
    if [[ ! -d "$dir" ]]; then
        log_error "OP_BACKUP_NAS_DIR=${dir} is not a folder: mount the NAS share there first. Nothing was started."
        return 1
    fi
    mount="$(_backup_nas_mount_of "$dir")"
    install_mount="$(_backup_nas_mount_of "$install")"
    if [[ -z "$mount" ]]; then
        log_error "cannot tell which mount ${dir} is on (findmnt failed): the NAS share is not proven mounted. Nothing was started."
        return 1
    fi
    if [[ "$mount" == / || "$mount" == "$install_mount" ]]; then
        log_error "OP_BACKUP_NAS_DIR=${dir} is on the same disk as this install (mount ${mount}), so the NAS share is not mounted: a backup would fill this disk and protect nothing. Mount the share, then start again. Nothing was started."
        return 1
    fi
}

# backup_nas_prepare PROJECT_DIR
backup_nas_prepare() {
    local root="$1" dir
    dir="$(backup_nas_value "$root/.env")"
    [[ -n "$dir" ]] || return 0
    backup_nas_require_mounted "$dir" "$root"
}
