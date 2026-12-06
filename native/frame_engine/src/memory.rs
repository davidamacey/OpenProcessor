//! The memory this engine may use, the base of the default host decode budget
//! (`OP_FRAME_ENGINE_HOST_DECODE_MIB`, `docs/design/large_photo_decode_plan.md` section 5).
//!
//! The cgroup v2 limit when this process is in one that has a number in `memory.max`
//! (<https://docs.kernel.org/admin-guide/cgroup-v2.html>: `max` means no limit), else the kernel's
//! `MemAvailable` estimate from `/proc/meminfo` (`proc_meminfo(5)`). Read once at start, as the
//! decode lanes are derived once from the cores.

use std::fs;

use procfs::{Current, Meminfo};

/// The cgroup v2 file of the process's own group, as mounted in a container.
const CGROUP_LIMIT: &str = "/sys/fs/cgroup/memory.max";

/// The limit in `memory.max`: a number of bytes, or `None` for `max` and for text that is neither.
#[must_use]
pub fn parse_cgroup_limit(text: &str) -> Option<u64> {
    text.trim().parse().ok()
}

/// Bytes this process can use: the cgroup limit when it is a number, else `MemAvailable`; `None`
/// when neither can be read.
#[must_use]
pub fn usable_bytes() -> Option<u64> {
    fs::read_to_string(CGROUP_LIMIT)
        .ok()
        .and_then(|t| parse_cgroup_limit(&t))
        .or_else(|| Meminfo::current().ok()?.mem_available)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_number_is_the_limit_and_max_is_none() {
        assert_eq!(parse_cgroup_limit("17179869184\n"), Some(17_179_869_184));
        assert_eq!(parse_cgroup_limit("max\n"), None);
        assert_eq!(parse_cgroup_limit(""), None);
    }

    #[test]
    fn this_host_reports_some_memory() {
        assert!(usable_bytes().is_some_and(|b| b > 0));
    }
}
