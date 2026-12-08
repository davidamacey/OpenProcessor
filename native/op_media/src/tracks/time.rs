//! ExifTool's embedded date and time text as seconds since the Unix epoch, and back as ISO 8601.

use crate::capture::clock::{civil, days_from_civil};

/// `YYYY:MM:DD HH:MM:SS`, then optionally `.fff` and `Z` or `+HH:MM`/`-HH:MM`, as seconds since
/// 1970-01-01T00:00:00Z. A time with no zone is UTC (the GPS clock of an embedded document is).
/// `None` for anything else, including a date of year 0 and a month or day out of range.
#[must_use]
pub(super) fn parse_gps_time(text: &str) -> Option<f64> {
    let text = text.trim();
    let (date, rest) = text.split_once([' ', 'T'])?;
    let mut date = date.split([':', '-']);
    let (year, month, day) = (
        date.next()?.parse::<i64>().ok()?,
        date.next()?.parse::<i64>().ok()?,
        date.next()?.parse::<i64>().ok()?,
    );
    if date.next().is_some() || year < 1 || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let split = rest.find(['Z', '+', '-']).unwrap_or(rest.len());
    let (clock, zone) = rest.split_at(split);
    let mut parts = clock.split(':');
    let hour: i64 = parts.next()?.parse().ok()?;
    let minute: i64 = parts.next()?.parse().ok()?;
    let seconds: f64 = parts.next()?.parse().ok()?;
    if parts.next().is_some()
        || !(0..24).contains(&hour)
        || !(0..60).contains(&minute)
        || !(0.0..61.0).contains(&seconds)
    {
        return None;
    }
    let offset = zone_minutes(zone)?;
    #[expect(
        clippy::cast_precision_loss,
        reason = "seconds since the epoch are far below 2^53"
    )]
    let base = (days_from_civil(year, month, day) * 86_400 + hour * 3600 + minute * 60) as f64;
    Some(base + seconds - f64::from(offset) * 60.0)
}

fn zone_minutes(zone: &str) -> Option<i32> {
    let Some(sign) = zone.chars().next() else {
        return Some(0);
    };
    if sign == 'Z' {
        return (zone.len() == 1).then_some(0);
    }
    let (hours, minutes) = zone[1..].split_once(':')?;
    let total = hours.parse::<i32>().ok()? * 60 + minutes.parse::<i32>().ok()?;
    Some(if sign == '-' { -total } else { total })
}

/// `YYYY-MM-DDTHH:MM:SS.mmmZ` of `seconds` since the epoch, rounded to the millisecond.
#[must_use]
pub(super) fn iso_utc(seconds: f64) -> String {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a clock reading is a few billion milliseconds at most"
    )]
    let millis = (seconds * 1000.0).round() as i64;
    let (year, month, day, hour, minute, second) = civil(millis.div_euclid(1000));
    let fraction = millis.rem_euclid(1000);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{fraction:03}Z")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gps_times_are_utc_unless_they_carry_a_zone() {
        // 2023-10-10T12:00:00Z is 1696939200 (checked with `date -u -d 2023-10-10T12:00:00Z +%s`).
        assert_eq!(
            parse_gps_time("2023:10:10 12:00:00.000"),
            Some(1_696_939_200.0)
        );
        assert_eq!(
            parse_gps_time("2023:10:10 12:00:00.5Z"),
            Some(1_696_939_200.5)
        );
        assert_eq!(
            parse_gps_time("2023:10:10 14:00:00+02:00"),
            Some(1_696_939_200.0)
        );
        assert_eq!(
            parse_gps_time("2023:10:10 07:00:00-05:00"),
            Some(1_696_939_200.0)
        );
        for bad in [
            "",
            "0000:00:00 00:00:00",
            "2023:13:10 12:00:00",
            "2023:10:10",
            "2023:10:10 25:00:00",
            "x",
        ] {
            assert_eq!(parse_gps_time(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn iso_keeps_milliseconds_and_the_z() {
        assert_eq!(iso_utc(1_696_939_200.0), "2023-10-10T12:00:00.000Z");
        assert_eq!(iso_utc(1_696_939_200.499_6), "2023-10-10T12:00:00.500Z");
        assert_eq!(iso_utc(0.0), "1970-01-01T00:00:00.000Z");
    }
}
