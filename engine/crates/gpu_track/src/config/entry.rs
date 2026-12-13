//! One `key: value` line of the file and the typed readers every group's keys use.

use super::{ConfigError, syntax};

/// One `key: value` line.
pub(super) struct Entry {
    pub(super) line: usize,
    pub(super) key: String,
    pub(super) value: String,
}

pub(super) fn entry_of(line: usize, content: &str) -> Result<Entry, ConfigError> {
    let (key, value) = content
        .trim()
        .split_once(':')
        .ok_or_else(|| syntax(line, "expected key: value"))?;
    let (key, value) = (key.trim(), value.trim());
    if key.is_empty() || value.is_empty() {
        return Err(syntax(line, "expected key: value with a scalar value"));
    }
    Ok(Entry {
        line,
        key: key.to_owned(),
        value: value.to_owned(),
    })
}

/// A refusal of a combination of keys, known only at the end of the file (no line).
pub(super) fn refusal(section: &str, key: &str, value: &str, reason: &'static str) -> ConfigError {
    ConfigError::Unsupported {
        line: 0,
        section: section.to_owned(),
        key: key.to_owned(),
        value: value.to_owned(),
        reason,
    }
}

impl Entry {
    pub(super) fn bad(&self, section: &str, expected: &'static str) -> ConfigError {
        ConfigError::BadValue {
            line: self.line,
            section: section.to_owned(),
            key: self.key.clone(),
            value: self.value.clone(),
            expected,
        }
    }

    pub(super) fn unknown(&self, section: &str) -> ConfigError {
        ConfigError::UnknownKey {
            line: self.line,
            section: section.to_owned(),
            key: self.key.clone(),
        }
    }

    pub(super) fn unsupported(&self, section: &str, reason: &'static str) -> ConfigError {
        ConfigError::Unsupported {
            line: self.line,
            section: section.to_owned(),
            key: self.key.clone(),
            value: self.value.clone(),
            reason,
        }
    }

    pub(super) fn float(&self, section: &str) -> Result<f64, ConfigError> {
        self.value
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| self.bad(section, "a number"))
    }

    pub(super) fn unit(&self, section: &str) -> Result<f32, ConfigError> {
        let v = self.float(section)?;
        if (0.0..=1.0).contains(&v) {
            Ok(v as f32)
        } else {
            Err(self.bad(section, "a number from 0 to 1"))
        }
    }

    pub(super) fn weight(&self, section: &str) -> Result<f32, ConfigError> {
        let v = self.float(section)?;
        if v >= 0.0 {
            Ok(v as f32)
        } else {
            Err(self.bad(section, "a number from 0"))
        }
    }

    pub(super) fn variance(&self, section: &str) -> Result<f64, ConfigError> {
        let v = self.float(section)?;
        if v > 0.0 {
            Ok(v)
        } else {
            Err(self.bad(section, "a number above 0"))
        }
    }

    /// A noise weight: negative leaves it unset (the documented default is -0.1), above zero sets
    /// it; zero would mean no noise at all and is refused.
    pub(super) fn noise_weight(&self, section: &str) -> Result<Option<f64>, ConfigError> {
        let v = self.float(section)?;
        if v < 0.0 {
            Ok(None)
        } else if v > 0.0 {
            Ok(Some(v))
        } else {
            Err(self.bad(
                section,
                "a number above 0 to set the weight or below 0 to leave it unset",
            ))
        }
    }

    pub(super) fn count(&self, section: &str) -> Result<u32, ConfigError> {
        self.value
            .parse::<u32>()
            .map_err(|_| self.bad(section, "a whole number from 0"))
    }

    pub(super) fn flag(&self, section: &str) -> Result<bool, ConfigError> {
        match self.value.as_str() {
            "0" => Ok(false),
            "1" => Ok(true),
            _ => Err(self.bad(section, "0 or 1")),
        }
    }
}
