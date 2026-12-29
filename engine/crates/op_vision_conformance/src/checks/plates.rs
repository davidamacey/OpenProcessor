//! P2: a plate lies in the vehicle its origin names, and vehicles named by class are rows of a detector.

use op_vision_proto::limits::MAX_VEHICLE_CLASSES;
use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::{Box as Rect, Plate, PlatesResult, Task};

use super::{Found, Verdict, not_served};
use crate::compare::TOLERANCE;
use crate::context::{Context, refused};
use crate::wire::{Answer, Call, analyze, boxes};

fn within(plate: Rect, vehicle: Rect) -> bool {
    plate.x1 >= vehicle.x1 - TOLERANCE
        && plate.y1 >= vehicle.y1 - TOLERANCE
        && plate.x2 <= vehicle.x2 + TOLERANCE
        && plate.y2 <= vehicle.y2 + TOLERANCE
}

/// Every plate names one of `vehicles`, which are boxes of `task`, and lies in it.
fn on_vehicles(result: &PlatesResult, task: Task, vehicles: &[Rect]) -> Result<(), String> {
    let vehicle_of = |plate: &Plate| {
        let origin = plate.vehicle.filter(|origin| origin.task() == task)?;
        vehicles.get(usize::try_from(origin.index).ok()?).copied()
    };
    for plate in &result.plates {
        let vehicle = vehicle_of(plate).ok_or_else(|| {
            format!(
                "Plates: the vehicle {:?} of a plate is no box of {task:?}",
                plate.vehicle
            )
        })?;
        if !plate.r#box.is_some_and(|area| within(area, vehicle)) {
            return Err(format!(
                "Plates: {:?} is outside its vehicle {vehicle:?}",
                plate.r#box
            ));
        }
    }
    Ok(())
}

/// The plates of one call of `Plates` in `vehicles`.
async fn alone(context: &Context, vehicles: Vec<Rect>) -> Result<PlatesResult, String> {
    let mut call = context
        .sample(Task::Plates, context.image())
        .ok_or("no sample")?;
    if let Call::Plates(message) = &mut call {
        message.spec.get_or_insert_default().vehicle_boxes = vehicles;
    }
    match context.answer(call).await? {
        Answer::Plates(response) => Ok(response.result.unwrap_or_default()),
        _ => Err("the answer of another method".to_owned()),
    }
}

/// Vehicles named by class, in `Analyze`: rows of its `detect`, and nothing without one.
async fn by_class(context: &Context) -> Result<(), String> {
    let detector = context
        .capability(Task::Detect)
        .and_then(|c| c.models.first());
    let mut classes = detector.map_or_else(Vec::new, |model| model.class_names.clone());
    classes.truncate(MAX_VEHICLE_CLASSES);
    let ask = |detect: bool| {
        let mut request = analyze(context.image(), |task| {
            task == Task::Plates || (detect && task == Task::Detect)
        });
        let spec = request.plates.get_or_insert_default();
        spec.vehicle_classes.clone_from(&classes);
        Call::Analyze(Box::new(request))
    };
    let answer = context.send(ask(false)).await;
    let what = "vehicle classes with no detect";
    refused(answer, Reason::RequestMalformed, what)?;
    let Answer::Analyze(response) = context.answer(ask(true)).await? else {
        return Err("the answer of another method".to_owned());
    };
    let rows = response.detect.unwrap_or_default().detections;
    let rows: Vec<Rect> = rows.iter().filter_map(|row| row.r#box).collect();
    on_vehicles(&response.plates.unwrap_or_default(), Task::Detect, &rows)
}

pub(super) async fn p2(context: &Context) -> Found {
    if !context.served(Task::Plates) {
        return Ok(not_served("Plates is not served"));
    }
    let own = boxes();
    let result = alone(context, own.clone()).await?;
    on_vehicles(&result, Task::Unspecified, &own)?;
    let whole = alone(context, Vec::new()).await?;
    if whole.plates.iter().any(|plate| plate.vehicle.is_some()) {
        return Err("Plates: a plate of the whole image names a vehicle".to_owned());
    }
    let mut call = context
        .sample(Task::Plates, context.image())
        .ok_or("no sample")?;
    if let Call::Plates(message) = &mut call {
        message.spec.get_or_insert_default().vehicle_classes = vec!["car".to_owned()];
    }
    let answer = context.send(call).await;
    refused(
        answer,
        Reason::RequestMalformed,
        "vehicle classes in Plates",
    )?;
    if context.served(Task::Analyze) && context.served(Task::Detect) {
        by_class(context).await?;
    }
    Ok(Verdict::Passed)
}
