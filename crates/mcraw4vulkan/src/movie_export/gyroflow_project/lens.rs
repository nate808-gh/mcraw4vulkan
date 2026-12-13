//! A deliberate selection can override metadata. A batch searches only its parent.
use super::*;
use mcraw4vulkan_core::SensorRegistration;
use std::cell::OnceCell;
use std::cmp::Reverse;

pub(super) fn is_json(path: &Path) -> bool {
    path.extension()
        .is_some_and(|v| v.eq_ignore_ascii_case("json"))
}

#[derive(Debug, Clone)]
pub(super) struct Profile {
    pub path: PathBuf,
    pub calibration: Value,
    pub advisory: Option<LensAdvisory>,
}

impl Profile {
    fn read(path: &Path) -> Result<Self> {
        Ok(Self {
            path: path.to_owned(),
            calibration: load_project_lens(path)?,
            advisory: None,
        })
    }
}

pub(super) struct Profiles<'a> {
    path: Option<&'a Path>,
    intent: LensIntent,
    selected: OnceCell<Result<Profile, String>>,
    neighbors: OnceCell<Result<Vec<Profile>, String>>,
}

#[derive(Debug)]
pub(super) enum LensIssue {
    NotSelected,
    Unavailable(String),
    NoMatch,
    Ambiguous,
}

impl LensIssue {
    pub fn reason(&self, camera: &Value, facts: &PipeExampleFacts, intent: LensIntent) -> String {
        let view = focal_view(camera)
            .map(|v| format!("{v:.0} mm "))
            .unwrap_or_default();
        let retry = match (intent, self) {
            (LensIntent::Batch, _) => " Retry this clip individually with its lens profile.",
            (_, Self::Ambiguous) => " Select one explicitly.",
            _ => "",
        };
        match self {
            Self::NotSelected => format!("Gyro data found. Select {}.", matching_lens(camera)),
            Self::Unavailable(_) => "Select a readable, valid lens profile.".into(),
            Self::NoMatch => format!(
                "No matching {view}profile for {}×{}.{retry}",
                facts.width, facts.height
            ),
            Self::Ambiguous => format!("Multiple {view}profiles match.{retry}"),
        }
    }
}

pub(super) fn focal_view(camera: &Value) -> Option<f64> {
    let values = camera["focalLengths"].as_array()?;
    match values.as_slice() {
        [v] => v.as_f64().filter(|f| f.is_finite() && *f > 0.0),
        _ => None,
    }
}

fn ident(value: &Value) -> Option<String> {
    let text = value
        .as_str()?
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    (!matches!(
        text.as_str(),
        "" | "unknown" | "null" | "none" | "n/a" | "unspecified"
    ))
    .then_some(text)
}

// Only an unqualified family and that same family with a generation can
// partially agree. Never equate different generations or arbitrary prefixes.
fn family(model: &str) -> Option<&str> {
    let (base, generation) = model.strip_suffix(" generation)")?.rsplit_once(" (")?;
    (!base.is_empty() && !generation.is_empty()).then_some(base)
}

fn without_make<'a>(model: &'a str, make: Option<&str>) -> &'a str {
    make.and_then(|m| model.strip_prefix(m))
        .and_then(|rest| rest.strip_prefix(' '))
        .unwrap_or(model)
}

// Ordered from weakest to strongest. Nearby ranks equivalent-view
// distances in millionths of a millimetre, with smaller distances first.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum View {
    Missing,
    Nearby(Reverse<u32>),
    Nominal,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Evidence {
    Conflict,
    Unverified,
    Guess { specific: bool, view: View },
    Verified,
}

fn label_mm(lens: &Value) -> Option<(f64, bool)> {
    let label = ident(&lens["lens_model"])?;
    let equivalent = label.strip_suffix("equivalent");
    let mm = equivalent
        .unwrap_or(&label)
        .trim_end()
        .strip_suffix("mm")?
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|mm| mm.is_finite() && *mm > 0.)?;
    Some((mm, equivalent.is_some()))
}

fn metadata_match(
    camera: &Value,
    lens: &Value,
    physical_mm: Option<f64>,
    explicit: bool,
) -> Evidence {
    let device = &camera["extraData"]["postProcessSettings"]["metadata"];
    let mut models = [
        &device["build.model"],
        &device["buildModel"],
        &device["buildName"],
        &camera["deviceSpecificProfile"]["deviceModel"],
        &camera["uniqueCameraModel"],
    ]
    .into_iter()
    .filter_map(ident);
    let make = ["build.manufacturer", "buildManufacturer", "build.brand"]
        .iter()
        .find_map(|key| ident(&device[*key]));
    let brand = ident(&lens["camera_brand"]);
    // MotionCam names the producer and includes the make in camera_model.
    let native = brand.as_deref() == Some("motioncam");
    if !native
        && make
            .as_ref()
            .zip(brand.as_ref())
            .is_some_and(|(a, b)| a != b)
    {
        return Evidence::Conflict;
    }
    let specific = match (models.next(), ident(&lens["camera_model"])) {
        (Some(mut model), Some(profile)) => {
            let make = make.as_deref().or(brand.as_deref());
            if !explicit {
                // Refine only the same family. Unrelated aliases keep their
                // existing precedence, but two explicit generations conflict.
                for other in models {
                    let current = without_make(&model, make);
                    let candidate = without_make(&other, make);
                    let Some(base) = family(candidate) else {
                        continue;
                    };
                    if current == base {
                        model = other;
                    } else if current != candidate && family(current) == Some(base) {
                        return Evidence::Conflict;
                    }
                }
            }
            let device = without_make(&model, make);
            let profile = without_make(&profile, make);
            if device == profile {
                true
            } else if !explicit
                && (family(device) == Some(profile) || family(profile) == Some(device))
            {
                false
            } else {
                return Evidence::Conflict;
            }
        }
        // A manual choice with no model can still have a conflicting view.
        _ if explicit => false,
        _ => return Evidence::Unverified,
    };

    let confirmation = if specific {
        Evidence::Verified
    } else {
        Evidence::Unverified
    };
    let view = focal_view(camera);
    let numeric = lens["focal_length"]
        .as_f64()
        .filter(|v| v.is_finite() && *v > 0.);
    let physical = |mm: f64| physical_mm.map(|v| (v - mm).abs() <= 0.05);
    let (equivalent, labeled_view) = match label_mm(lens) {
        // Preserve the manual physical-lens check. A physical lens alone
        // cannot identify a delivered view (e.g. two zooms of one camera).
        Some((mm, false)) if native || physical(mm) == Some(true) => {
            // Reject a contradictory native physical label even when
            // the separate focal_length is absent.
            if physical(mm) == Some(false) {
                return Evidence::Conflict;
            }
            let separate = numeric.filter(|f| (f - mm).abs() > 0.05);
            if explicit {
                if separate.zip(view).is_some_and(|(f, v)| (v - f).abs() > 0.5) {
                    return Evidence::Conflict;
                }
                return if physical_mm.is_some() {
                    confirmation
                } else {
                    Evidence::Unverified
                };
            }
            (separate, false)
        }
        Some((mm, _)) => (Some(mm), true),
        None if explicit => return Evidence::Unverified,
        None => (numeric.filter(|&mm| physical(mm) != Some(true)), false),
    };
    let view = match view.zip(equivalent) {
        None if explicit => return Evidence::Unverified,
        None => View::Missing,
        Some((v, mm)) => {
            let distance = (v - mm).abs();
            // The existing nominal check allows half a millimetre. Outside
            // it, only overlapping whole-mm rounding intervals can be guesses.
            if distance <= 0.5 {
                if labeled_view && (specific || explicit) {
                    return confirmation;
                }
                View::Nominal
            } else if !explicit && distance <= 1.0 {
                // Only quantize the tie-breaker, after both threshold checks.
                View::Nearby(Reverse((distance * 1_000_000.).round() as u32))
            } else {
                return Evidence::Conflict;
            }
        }
    };
    Evidence::Guess { specific, view }
}

// Descriptive fields can differ between downloads of the same calibration.
fn same_optics(a: &Value, b: &Value, readout: f64) -> bool {
    validate_calibration(a, b).is_ok()
        && ["orig_dimension", "output_dimension"]
            .iter()
            .all(|k| a[*k] == b[*k] || dimensions_equal(&a[*k], &b[*k]))
        && a["rig"] == b["rig"]
        && a["global_shutter"] == b["global_shutter"]
        && (readout == 0. || a["frame_readout_direction"] == b["frame_readout_direction"])
}

// Map a plain, declared open-gate calibration to a proven sensor rectangle.
// Gyroflow centers symmetric profiles at (w/2,h/2) and scales the principal
// point in that coordinate convention. Keep a displaced center active.
fn cropped_profile(profile: &Profile, map: SensorRegistration) -> Option<Profile> {
    let lens = &profile.calibration;
    let open_gate = ["note", "camera_setting"].iter().any(|key| {
        lens[*key].as_str().is_some_and(|text| {
            let text = text.trim();
            text.eq_ignore_ascii_case("open-gate") || text.eq_ignore_ascii_case("open gate")
        })
    });
    let full = json!({"w": map.full.width, "h": map.full.height});
    if !open_gate
        || !dimensions_equal(&lens["calib_dimension"], &full)
        || !dimensions_equal(&lens["orig_dimension"], &full)
        || (!lens["output_dimension"].is_null()
            && !dimensions_equal(&lens["output_dimension"], &full))
        || !matches!(
            lens["distortion_model"].as_str(),
            None | Some("opencv_fisheye" | "opencv_standard")
        )
        || [
            "crop",
            "interpolations",
            "rig",
            "digital_lens",
            "digital_lens_params",
        ]
        .iter()
        .any(|k| !lens[*k].is_null())
        || ["input_horizontal_stretch", "input_vertical_stretch"]
            .iter()
            .any(|k| lens[*k].as_f64().unwrap_or(1.0) != 1.0)
    {
        return None;
    }

    let mut mapped = profile.clone();
    let v = &mut mapped.calibration;
    let dimension = json!({"w":map.stored.width,"h":map.stored.height});
    for key in ["orig_dimension", "calib_dimension", "output_dimension"] {
        v[key] = dimension.clone();
    }
    let matrix = &mut v["fisheye_params"]["camera_matrix"];
    if matrix[2][0].as_f64()? != 0. || matrix[2][1].as_f64()? != 0. || matrix[2][2].as_f64()? != 1.
    {
        return None;
    }
    let mut asymmetrical = lens["asymmetrical"].as_bool().unwrap_or(false);
    for (i, (source_size, output_size)) in [
        (map.full.width, map.stored.width),
        (map.full.height, map.stored.height),
    ]
    .into_iter()
    .enumerate()
    {
        let spacing = f64::from(map.spacing[i]);
        let center = if lens["asymmetrical"].as_bool().unwrap_or(false) {
            matrix[i][2].as_f64()?
        } else {
            f64::from(source_size) / 2.
        };
        let center = (center - f64::from(map.origin[i])) / spacing;
        for col in 0..2 {
            matrix[i][col] = json!(matrix[i][col].as_f64()? / spacing);
        }
        matrix[i][2] = json!(center);
        asymmetrical |= center != f64::from(output_size) / 2.;
    }
    v["asymmetrical"] = json!(asymmetrical);
    v["compatible_settings"] = json!([]);
    v["identifier"] = json!("");
    v["official"] = json!(false);
    v["note"] = json!(format!(
        "Open-gate calibration mapped to sensor origin ({}, {}), pixel spacing {} × {}.",
        map.origin[0], map.origin[1], map.spacing[0], map.spacing[1]
    ));
    Some(mapped)
}

impl<'a> Profiles<'a> {
    pub fn new(path: Option<&'a Path>, intent: LensIntent) -> Self {
        Self {
            path,
            intent,
            selected: OnceCell::new(),
            neighbors: OnceCell::new(),
        }
    }

    pub fn resolve(
        &self,
        camera: &Value,
        facts: &PipeExampleFacts,
        physical_mm: Option<f64>,
        readout: f64,
        registration: Option<SensorRegistration>,
    ) -> Result<Profile, LensIssue> {
        let path = self.path.ok_or(LensIssue::NotSelected)?;
        // A same-sized neighboring profile has no evidence for a particular
        // clipped origin. A deliberate direct choice still belongs to the user.
        let clipped = registration.filter(|g| {
            g.original != g.full
                || [
                    (g.stored.width, g.full.width),
                    (g.stored.height, g.full.height),
                ]
                .into_iter()
                .enumerate()
                .any(|(i, (stored, full))| {
                    u64::from(stored) * u64::from(g.spacing[i]) + 2 * u64::from(g.origin[i])
                        != u64::from(full)
                })
        });
        let fit = |candidate: &Profile, explicit| {
            if let Ok(exact) = check_geometry(facts, &candidate.calibration, readout) {
                if clipped.is_none() || (explicit && exact) {
                    return Some((if exact { 2 } else { 1 }, candidate.clone()));
                }
            }
            let map = clipped?;
            if (facts.width, facts.height) != (map.stored.width, map.stored.height) {
                return None;
            }
            let mapped = cropped_profile(candidate, map)?;
            check_geometry(facts, &mapped.calibration, readout).ok()?;
            Some((0, mapped))
        };
        let manual = self.intent == LensIntent::Manual;
        let selected = self
            .selected
            .get_or_init(|| Profile::read(path).map_err(|e| format!("{e:#}")));
        let selected_fit = match selected {
            Ok(profile) => fit(profile, manual),
            // A broken JSON can never supply optics. In a batch its folder
            // can still contain a valid calibration for this clip.
            Err(_) if !manual && is_json(path) && path.is_file() => None,
            Err(e) => return Err(LensIssue::Unavailable(e.clone())),
        };
        let mut best = None;
        if let Some((geometry, mut profile)) = selected_fit {
            let evidence = metadata_match(camera, &profile.calibration, physical_mm, manual);
            if evidence == Evidence::Verified {
                return Ok(profile);
            }
            if manual {
                profile.advisory = Some(LensAdvisory::Manual(if evidence == Evidence::Conflict {
                    "Lens metadata does not match exactly. Using selected profile; review stabilized footage."
                } else {
                    "Lens match unverified. Using selected profile; review stabilized footage."
                }));
                return Ok(profile);
            }
            if let Evidence::Guess { .. } = evidence {
                best = Some(((evidence, geometry), profile));
            }
        }
        let neighbors = self
            .neighbors
            .get_or_init(|| {
                let entries = fs::read_dir(path.parent().unwrap_or(Path::new(".")))
                    .map_err(|e| e.to_string())?;
                let mut profiles = Vec::new();
                for entry in entries {
                    let entry = entry.map_err(|e| e.to_string())?;
                    let p = entry.path();
                    if p != path && is_json(&p) && entry.file_type().is_ok_and(|ty| ty.is_file()) {
                        if let Ok(candidate) = Profile::read(&p) {
                            profiles.push(candidate);
                        }
                    }
                }
                profiles.sort_by(|a, b| a.path.cmp(&b.path));
                Ok(profiles)
            })
            .as_ref()
            .map_err(|e| LensIssue::Unavailable(e.clone()))?;
        let mut ambiguous = false;
        for candidate in neighbors {
            let evidence = metadata_match(camera, &candidate.calibration, physical_mm, false);
            if evidence != Evidence::Verified
                && (manual || !matches!(evidence, Evidence::Guess { .. }))
            {
                continue;
            }
            let Some((geometry, profile)) = fit(candidate, false) else {
                continue;
            };
            let rank = (evidence, geometry);
            match &best {
                Some((old, _)) if *old > rank => (),
                Some((old, existing)) if *old == rank => {
                    ambiguous |= !same_optics(&existing.calibration, &profile.calibration, readout);
                }
                _ => {
                    best = Some((rank, profile));
                    ambiguous = false;
                }
            }
        }
        if ambiguous {
            return Err(LensIssue::Ambiguous);
        }
        let ((evidence, _), mut profile) = best.ok_or(LensIssue::NoMatch)?;
        if let Evidence::Guess { .. } = evidence {
            profile.advisory = Some(LensAdvisory::Guessed);
        }
        Ok(profile)
    }
}
