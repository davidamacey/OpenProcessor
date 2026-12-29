//! N1: class identity is the name, from the list of the model that answered.

use std::collections::{HashMap, HashSet};

use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::Task;
use prost_reflect::ReflectMessage;

use super::{Found, looked, sampled};
use crate::context::{Context, refused};
use crate::walk::{text, walk};
use crate::wire::Call;

const NO_SUCH_CLASS: &str = "op-conformance-no-such-class";

/// A request filter with a name the model does not have is refused.
async fn unknown_filter(context: &Context) -> Result<bool, String> {
    let mut checked = false;
    for task in [Task::Detect, Task::Segment, Task::Oriented] {
        let Some(mut call) = context
            .sample(task, context.image())
            .filter(|_| context.served(task))
        else {
            continue;
        };
        let filter = match &mut call {
            Call::Detect(m) => &mut m.spec.get_or_insert_default().filter,
            Call::Segment(m) => &mut m.spec.get_or_insert_default().filter,
            Call::Oriented(m) => &mut m.spec.get_or_insert_default().filter,
            _ => continue,
        };
        filter.get_or_insert_default().class_names = vec![NO_SUCH_CLASS.to_owned()];
        let name = call.name();
        refused(context.send(call).await, Reason::ClassNameUnknown, name)?;
        checked = true;
    }
    Ok(checked)
}

pub(super) async fn n1(context: &Context) -> Found {
    let classes: HashMap<&str, HashSet<&str>> = context
        .capabilities
        .tasks
        .iter()
        .flat_map(|task| &task.models)
        .filter(|model| !model.class_names.is_empty())
        .filter_map(|model| {
            let name = model.model.as_ref()?.name.as_str();
            Some((name, model.class_names.iter().map(String::as_str).collect()))
        })
        .collect();
    let every: HashSet<&str> = classes.values().flatten().copied().collect();
    let mut checked = false;
    for answer in sampled(context).await? {
        walk(&answer, &mut |node| {
            if node
                .message
                .descriptor()
                .get_field_by_name("class_name")
                .is_none()
            {
                return Ok(());
            }
            let class = text(node.message, "class_name");
            let model = node.nearest("model").map(|model| text(&model, "name"));
            let known = model
                .as_deref()
                .and_then(|model| classes.get(model))
                .unwrap_or(&every);
            if !known.contains(class.as_str()) {
                return Err(format!(
                    "the class `{class}` is not of the model {}",
                    model.unwrap_or_default()
                ));
            }
            checked = true;
            Ok(())
        })?;
    }
    let filtered = unknown_filter(context).await?;
    Ok(looked(checked || filtered))
}
