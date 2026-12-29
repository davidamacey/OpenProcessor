//! Every message of one answer, with the messages that hold it, so that a rule is written for a
//! message type and applies wherever that type turns up.

use prost_reflect::{DynamicMessage, Value};

/// One message of an answer.
pub(crate) struct Node<'a> {
    pub(crate) message: &'a DynamicMessage,
    /// The name of the field that holds it; empty for the answer itself.
    pub(crate) field: String,
    /// The messages that hold it, the answer first.
    pub(crate) above: &'a [&'a DynamicMessage],
}

impl Node<'_> {
    /// The message that holds this one.
    pub(crate) fn parent(&self) -> Option<&DynamicMessage> {
        self.above.last().copied()
    }

    /// The first of this message and its holders, inner first, that has `field` set.
    pub(crate) fn nearest(&self, field: &str) -> Option<DynamicMessage> {
        std::iter::once(self.message)
            .chain(self.above.iter().rev().copied())
            .find(|message| message.has_field_by_name(field))
            .and_then(|message| message.get_field_by_name(field))
            .and_then(|value| value.as_message().cloned())
    }
}

type Visit<'v> = dyn FnMut(&Node<'_>) -> Result<(), String> + 'v;

fn inner<'a>(
    message: &'a DynamicMessage,
    field: String,
    above: &mut Vec<&'a DynamicMessage>,
    visit: &mut Visit<'_>,
) -> Result<(), String> {
    visit(&Node {
        message,
        field,
        above,
    })?;
    above.push(message);
    for (held, value) in message.fields() {
        let items = match value {
            Value::List(items) => items.as_slice(),
            other => std::slice::from_ref(other),
        };
        for item in items {
            if let Value::Message(child) = item {
                inner(child, held.name().to_owned(), above, visit)?;
            }
        }
    }
    above.pop();
    Ok(())
}

/// Visits every message of `answer`, holders first; stops at the first error.
pub(crate) fn walk(answer: &DynamicMessage, visit: &mut Visit<'_>) -> Result<(), String> {
    inner(answer, String::new(), &mut Vec::new(), visit)
}

pub(crate) fn number(message: &DynamicMessage, field: &str) -> f32 {
    message
        .get_field_by_name(field)
        .and_then(|value| value.as_f32())
        .unwrap_or_default()
}

pub(crate) fn integer(message: &DynamicMessage, field: &str) -> i32 {
    message
        .get_field_by_name(field)
        .and_then(|value| value.as_i32())
        .unwrap_or_default()
}

pub(crate) fn text(message: &DynamicMessage, field: &str) -> String {
    message
        .get_field_by_name(field)
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_default()
}

/// The messages of a repeated message field.
pub(crate) fn messages(message: &DynamicMessage, field: &str) -> Vec<DynamicMessage> {
    message
        .get_field_by_name(field)
        .and_then(|value| {
            value.as_list().map(|items| {
                items
                    .iter()
                    .filter_map(|item| item.as_message().cloned())
                    .collect()
            })
        })
        .unwrap_or_default()
}
