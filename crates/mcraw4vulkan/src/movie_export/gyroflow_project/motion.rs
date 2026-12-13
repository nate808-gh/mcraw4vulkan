//! Motion discovery for project export. Sensor units stay in rad/s until Gyroflow loads the GCSV.
use super::*;
use mcraw4vulkan_mcrawcontainer::{
    McrawContainer, MotionSample, MotionStreams, OisShifts, parse_clip,
};
use std::io::BufWriter;
use std::time::SystemTime;

#[derive(Debug)]
pub(super) enum MotionSource {
    Embedded { origin: i64 },
    Sidecar { path: PathBuf, digest: u128 },
}

#[derive(Debug, PartialEq)]
pub(super) struct RecordingStamp(u64, SystemTime);

impl RecordingStamp {
    pub(super) fn read(source: &Path) -> Result<Self> {
        let md = fs::metadata(source)?;
        Ok(Self(md.len(), md.modified()?))
    }
}

struct Gcsv {
    rows: Vec<(f64, [f64; 3])>, // seconds, rad/s in canonical Gyroflow axes
    digest: u128,
    count: usize,
}

fn finite(text: &str) -> Result<f64> {
    text.trim()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .context("invalid GCSV number")
}

fn read_sidecar(
    path: &Path,
    duration: f64,
    frame: f64,
    compare: bool,
    cancel: &AtomicBool,
) -> Result<Option<Gcsv>> {
    match fs::metadata(path) {
        Ok(m) => ensure!(m.is_file(), "GCSV is not a regular file"),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => match fs::symlink_metadata(path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
            Ok(_) => bail!("GCSV link target is missing"),
        },
        Err(e) => return Err(e.into()),
    }
    let file = fs::File::open(path)?;
    let meta = file.metadata()?;
    ensure!(
        meta.is_file() && meta.len() > 0,
        "GCSV is empty or not a regular file"
    );
    const LIMIT: u64 = 256 * 1024 * 1024;
    ensure!(meta.len() <= LIMIT, "GCSV exceeds size limit");
    let mut bytes = Vec::new();
    file.take(LIMIT + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 <= LIMIT, "GCSV exceeds size limit");
    let mut lines = std::str::from_utf8(&bytes)?.lines();
    ensure!(
        matches!(lines.next(), Some("GYROFLOW IMU LOG" | "CAMERA IMU LOG")),
        "invalid GCSV signature"
    );
    // Defaults and signed output-axis permutation follow the stock GCSV reader.
    let (mut tscale, mut gscale, mut axes) = (0.001, 1., *b"xzY");
    let columns = loop {
        let line = lines.next().context("missing GCSV sample columns")?.trim();
        if let Some((key, value)) = line.split_once(',') {
            let (key, value) = (key.trim(), value.trim());
            match key {
                "t" | "time" => {
                    let expected = ["gx", "gy", "gz", "ax", "ay", "az", "mx", "my", "mz"];
                    let fields: Vec<_> = value.split(',').map(str::trim).collect();
                    ensure!(
                        matches!(fields.len(), 3 | 6 | 9) && fields == expected[..fields.len()],
                        "unsupported GCSV columns"
                    );
                    break fields.len() + 1;
                }
                "tscale" | "gscale" | "ascale" | "mscale" => {
                    let scale = finite(value)?;
                    ensure!(scale > 0., "invalid GCSV scale");
                    if key == "tscale" {
                        tscale = scale;
                    } else if key == "gscale" {
                        gscale = scale;
                    }
                }
                "orientation" => {
                    axes = value
                        .as_bytes()
                        .try_into()
                        .context("invalid GCSV orientation")?;
                    let mut sorted = axes.map(|c| c.to_ascii_uppercase());
                    sorted.sort_unstable();
                    ensure!(sorted == *b"XYZ", "invalid GCSV orientation");
                }
                _ => (),
            }
        }
    };
    let mut rows = Vec::new();
    let mut count = 0usize;
    let mut first = None;
    let mut previous = None;
    for line in lines.filter(|s| !s.trim().is_empty()) {
        if count.is_multiple_of(1024) {
            ensure!(!cancel.load(Ordering::Relaxed), "Export canceled.");
        }
        let mut values = [0.; 10];
        let mut n = 0;
        for s in line
            .trim()
            .strip_suffix(',')
            .unwrap_or(line.trim())
            .split(',')
        {
            ensure!(n < columns, "extra GCSV sample columns");
            values[n] = finite(s)?;
            n += 1;
        }
        ensure!(matches!(n, 4 | 7 | 10), "incomplete GCSV sample row");
        let t = values[0] * tscale;
        let v = axes.map(|c| {
            values[1 + usize::from(c.to_ascii_uppercase() - b'X')]
                * gscale
                * if c.is_ascii_lowercase() { -1. } else { 1. }
        });
        ensure!(
            t.is_finite() && v.iter().all(|v| v.is_finite()),
            "nonfinite scaled GCSV sample"
        );
        if let Some(last) = previous {
            ensure!(
                t > last && t - last <= 2. * frame,
                "GCSV timestamps out of order or missing coverage"
            );
        }
        first.get_or_insert(t);
        previous = Some(t);
        count += 1;
        if compare {
            rows.push((t, v));
        }
    }
    ensure!(
        count >= 2 && previous.unwrap() - first.unwrap() + frame >= duration,
        "insufficient GCSV sample coverage"
    );
    Ok(Some(Gcsv {
        rows,
        count,
        digest: mcraw4vulkan_core::geometry_evidence_identity(&bytes),
    }))
}

fn frame_time(value: Option<&Value>) -> Result<f64> {
    match value {
        None => Ok(0.),
        Some(v) => v
            .as_f64()
            .or_else(|| v.as_str()?.parse().ok())
            .filter(|n| n.is_finite() && *n >= 0. && *n < i64::MAX as f64)
            .context("invalid exposure/readout timestamp"),
    }
}

fn capture_center(timestamp_ns: i64, md: &Value) -> Result<i64> {
    let half = ((frame_time(md.get("exposureTime"))? + frame_time(md.get("rollingShutterSkewNs"))?)
        * 0.5)
        .round() as i64;
    timestamp_ns
        .checked_add(half)
        .context("capture center overflow")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OisMode {
    Off,
    On,
    Unknown,
    Mixed,
}

impl OisMode {
    fn description(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::Unknown => "unspecified",
            Self::Mixed => "mixed",
        }
    }
}

#[derive(Debug)]
pub(super) struct RecordingOis {
    pub(super) mode: OisMode,
    pub(super) shifts: Result<Option<OisShifts>, String>,
}

impl RecordingOis {
    pub(super) fn needs_review(&self) -> bool {
        match &self.shifts {
            Err(_) => true,
            Ok(None) => false,
            // Mode-off Pixel tracks contain subpixel readings around zero. A shift larger
            // than a pixel diagonal contradicts that interpretation and needs review.
            Ok(Some(s)) if self.mode == OisMode::Off => s.peak_px > std::f64::consts::SQRT_2,
            Ok(Some(s)) => s.peak_px > 0.,
        }
    }

    fn describe(&self) -> String {
        let mode = self.mode.description();
        match &self.shifts {
            Err(e) => format!(
                "OIS mode {mode}. The recording advertises lens shifts that could not be read: {e}."
            ),
            Ok(Some(s)) => format!(
                "OIS mode {mode}. {} indexed lens positions, peak displacement {:.2} px.",
                s.count, s.peak_px
            ),
            Ok(None) if matches!(self.mode, OisMode::On | OisMode::Mixed) => format!(
                "The recording reports OIS mode {mode} without indexed lens shifts. Lens movement is unverified. For future Gyroflow shots, turn OIS off in MotionCam."
            ),
            Ok(None) => String::new(),
        }
    }

    pub(super) fn review_reason(&self) -> &'static str {
        match &self.shifts {
            Ok(Some(s)) if self.mode == OisMode::On && s.varies => {
                "OIS moved the lens during this recording."
            }
            Ok(Some(_)) => "The indexed lens positions need review for this recording's OIS mode.",
            _ => "The advertised lens movement cannot be verified.",
        }
    }

    pub(super) fn reports_enabled(&self) -> bool {
        self.mode == OisMode::On
    }
}

struct FrameClock {
    physical_mm: Option<f64>,
    origin: i64,
    end: i64,
    ois_mode: OisMode,
    embedded_clock_known: bool,
}

#[derive(Debug)]
pub(super) struct MotionReview {
    pub(super) gyro: GyroFact,
    pub(super) reason: &'static str,
    detail: String,
}

impl std::fmt::Display for MotionReview {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.detail)
    }
}
impl std::error::Error for MotionReview {}

fn frame_clock(
    container: &McrawContainer,
    step: f64,
    timing_source: Option<&GyroFact>,
    cancel: &AtomicBool,
) -> Result<FrameClock> {
    let clip = container.parsed_clip();
    let mut physical_mm = None;
    let mut first = None;
    let mut end = 0;
    let mut ois_mode = None;
    let mut embedded_clock_known = true;
    for (i, frame) in clip.frames().iter().enumerate() {
        ensure!(!cancel.load(Ordering::Relaxed), "Export canceled.");
        let md: Value = serde_json::from_str(&clip.read_frame_metadata_json(i)?)?;
        if i == 0 {
            physical_mm = md["focalLengthMm"]
                .as_f64()
                .filter(|v| v.is_finite() && *v > 0.0);
        }
        let mode = match md["oisMode"].as_i64() {
            Some(0) => OisMode::Off,
            Some(1) => OisMode::On,
            _ => OisMode::Unknown,
        };
        ois_mode = Some(match ois_mode {
            Some(previous) if mode != previous => OisMode::Mixed,
            _ => mode,
        });
        let Some(gyro) = timing_source else {
            first.get_or_insert(frame.timestamp_ns);
            continue;
        };
        embedded_clock_known &=
            md.get("exposureTime").is_some() && md.get("rollingShutterSkewNs").is_some();
        let timing_review = |detail: String| MotionReview {
            gyro: gyro.clone(),
            reason: "Irregular capture timing.",
            detail: format!("Timing review at frame {i}: {detail}"),
        };
        end = capture_center(frame.timestamp_ns, &md).map_err(|e| timing_review(e.to_string()))?;
        let origin = *first.get_or_insert(end);
        let elapsed = (i128::from(end) - i128::from(origin)) as f64;
        let error = elapsed - step * i as f64;
        // One tenth of a picture allows exposure jitter and rational timebase rounding,
        // while a dropped picture is roughly a full interval on either side of the step.
        if error.abs() > step * 0.1 {
            return Err(timing_review(format!(
                "capture center differs from PIPE presentation by {:.3} ms",
                error / 1e6
            ))
            .into());
        }
    }
    Ok(FrameClock {
        physical_mm,
        origin: first.context("empty video")?,
        end,
        ois_mode: ois_mode.unwrap_or(OisMode::Unknown),
        embedded_clock_known,
    })
}

fn delta_ns(t: i64, origin: i64) -> f64 {
    (i128::from(t) - i128::from(origin)) as f64
}

fn validate_stream(
    stream: &MotionStreams,
    camera: &Value,
    clock: &FrameClock,
    step: f64,
) -> Result<()> {
    ensure!(
        clock.embedded_clock_known
            && camera["timestampSource"] == 1
            && camera["sensorOrientation"] == 90
            && camera["lensFacing"] == 1,
        "unsupported capture-center timing, sensor time source or axis orientation"
    );
    let gyro = &stream.gyro;
    ensure!(
        delta_ns(gyro[0].timestamp_ns, clock.origin) <= step
            && delta_ns(clock.end, gyro.last().unwrap().timestamp_ns) <= step
            && gyro
                .windows(2)
                .all(|w| delta_ns(w[1].timestamp_ns, w[0].timestamp_ns) <= step * 2.),
        "embedded gyro does not cover video"
    );
    Ok(())
}

// Accept time in the sensor epoch, relative to picture zero, or relative to
// the first IMU sample. Compare actual overlapping samples, including axis signs.
#[derive(Debug, PartialEq, Eq)]
enum Agreement {
    CoversPictures,
    OutsidePictures,
    Unreconciled,
}

fn agree(side: &Gcsv, gyro: &[MotionSample], clock: &FrameClock, frame: f64) -> Agreement {
    let first = gyro[0].timestamp_ns;
    let picture_start = delta_ns(clock.origin, first) * 1e-9;
    let picture_end = delta_ns(clock.end, first) * 1e-9;
    let mut picture_match = false;
    let mut picture_candidate = false;
    let mut outside_match = false;
    for shift in [
        -(first as f64) * 1e-9,
        picture_start,
        0., // sidecar times measured directly from the first gyro sample
    ] {
        let mut pairs = 0;
        let mut start = None;
        let mut end = 0.;
        let mut all_agree = true;
        let mut pictures_agree = true;
        for &(t, v) in &side.rows {
            let s = t + shift;
            let j = gyro.partition_point(|g| delta_ns(g.timestamp_ns, first) * 1e-9 < s);
            if j == gyro.len() {
                break;
            }
            let left = &gyro[j.saturating_sub(1)];
            let right = &gyro[j];
            let a = delta_ns(left.timestamp_ns, first) * 1e-9;
            let b = delta_ns(right.timestamp_ns, first) * 1e-9;
            if s < a - 1e-6 {
                continue;
            }
            let mix = if b > a {
                ((s - a) / (b - a)).clamp(0., 1.)
            } else {
                0.
            };
            for (i, actual) in v.iter().enumerate() {
                let x = f64::from(left.axes[i]) * (1. - mix) + f64::from(right.axes[i]) * mix;
                if (x - actual).abs() > 0.002 + 0.02 * x.abs().max(actual.abs()) {
                    all_agree = false;
                    if s >= picture_start - frame && s <= picture_end + frame {
                        pictures_agree = false;
                    }
                    break;
                }
            }

            start.get_or_insert(s);
            end = s;
            pairs += 1;
        }
        if let Some(start) = start.filter(|_| pairs >= 2) {
            if start <= picture_start + frame && end >= picture_end - frame {
                picture_candidate = true;
                picture_match |= pictures_agree;
            } else if all_agree && end - start + frame >= picture_end - picture_start {
                outside_match = true;
            }
        }
    }
    match (picture_match, picture_candidate, outside_match) {
        (true, _, false) => Agreement::CoversPictures,
        (false, false, true) => Agreement::OutsidePictures,
        _ => Agreement::Unreconciled,
    }
}

#[derive(Debug)]
pub(super) struct Selection {
    pub source: MotionSource,
    pub count: usize,
    pub physical_mm: Option<f64>,
    pub detail: String,
    pub ois: RecordingOis,
}

#[derive(Debug)]
pub(super) struct MissingMotion(String);
impl std::fmt::Display for MissingMotion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(MISSING_MOTION)?;
        if !self.0.is_empty() {
            write!(f, " {}", self.0)?;
        }
        Ok(())
    }
}
impl std::error::Error for MissingMotion {}

pub(super) fn select(
    container: &McrawContainer,
    source: &Path,
    camera: &Value,
    cancel: &AtomicBool,
) -> Result<Selection> {
    let clip = container.parsed_clip();
    let rate = container.clip_info().timing.playback_frame_rate.reduced();
    let cadence = crate::PipeMovCadence::from_source_rate(rate.numerator, rate.denominator)?;
    let step = cadence.fps_den as f64 / cadence.fps_num as f64;
    let duration = step * clip.frame_count().saturating_sub(1) as f64;
    let path = sibling_motion(source);
    let shifts = clip
        .read_ois(|| cancel.load(Ordering::Relaxed))
        .map_err(|e| e.to_string());
    let streams = clip
        .read_motion(|| cancel.load(Ordering::Relaxed))
        .map_err(anyhow::Error::from);
    let side = read_sidecar(
        &path,
        duration,
        step,
        matches!(&streams, Ok(Some(_))),
        cancel,
    );
    ensure!(!cancel.load(Ordering::Relaxed), "Export canceled.");
    let missing_gyro = matches!((&streams, &side), (Ok(None), Ok(None)));
    // The sidecar is already validated. Embedded coverage still needs the
    // recorded picture clock, so do not claim an embedded selection here.
    let timing_source = match (&side, &streams) {
        (Ok(Some(log)), _) => Some(GyroFact::Selected {
            embedded: false,
            count: log.count,
        }),
        (_, Ok(Some(_))) => Some(GyroFact::Unchecked),
        _ => None,
    };
    let clock = frame_clock(container, step * 1e9, timing_source.as_ref(), cancel)?;
    let ois = RecordingOis {
        mode: clock.ois_mode,
        shifts,
    };
    let description = ois.describe();
    if missing_gyro {
        return Err(anyhow::Error::new(MissingMotion(description)));
    }
    let embedded = streams.and_then(|s| {
        if let Some(v) = &s {
            validate_stream(v, camera, &clock, step * 1e9)?;
        }
        Ok(s)
    });
    let (source, count, mut detail) = match (embedded, side) {
        (Ok(Some(s)), side) => {
            let reason = match side {
                Ok(Some(log)) => match agree(&log, &s.gyro, &clock, step) {
                    Agreement::CoversPictures => "; exact sibling agrees".to_owned(),
                    Agreement::OutsidePictures => format!(
                        "; {} matches sensor data outside the surviving pictures and is ineligible",
                        path.display()
                    ),
                    Agreement::Unreconciled => {
                        let detail = format!(
                            "Motion review: embedded gyro in {} and {} disagree or cannot be reconciled over the surviving pictures. {description}",
                            source.display(),
                            path.display()
                        );
                        return Err(MotionReview {
                            gyro: GyroFact::Both {
                                embedded: s.gyro.len(),
                                sidecar: log.count,
                            },
                            reason: "Motion sources disagree or cannot be aligned.",
                            detail,
                        }
                        .into());
                    }
                },
                Err(e) => format!("; unusable {}: {e:#}", path.display()),
                Ok(None) => String::new(),
            };
            (
                MotionSource::Embedded {
                    origin: clock.origin,
                },
                s.gyro.len(),
                format!(
                    "Embedded gyro: {} samples from {}{reason}",
                    s.gyro.len(),
                    source.display()
                ),
            )
        }
        (embedded, Ok(Some(log))) => {
            let reason = embedded
                .err()
                .map(|e| format!("; unusable embedded motion: {e:#}"))
                .unwrap_or_default();
            let detail = format!(
                "Sidecar gyro: {} samples from {}{reason}",
                log.count,
                path.display()
            );
            (
                MotionSource::Sidecar {
                    path,
                    digest: log.digest,
                },
                log.count,
                detail,
            )
        }
        (embedded, side) => {
            return Err(MotionReview {
                gyro: GyroFact::Unusable,
                reason: match (&embedded, &side) {
                    (Err(_), Err(_)) => "Embedded gyro and GCSV sidecar could not be validated.",
                    (Err(_), _) => "Embedded gyro could not be validated.",
                    _ => "GCSV sidecar could not be validated.",
                },
                detail: format!(
                    "No usable gyro. Embedded in {}: {}; {}: {}. {description}",
                    source.display(),
                    embedded.err().map_or("absent".into(), |e| e.to_string()),
                    path.display(),
                    side.err().map_or("absent".into(), |e| e.to_string())
                ),
            }
            .into());
        }
    };
    if !description.is_empty() {
        detail.push('\n');
        detail.push_str(&description);
    }
    Ok(Selection {
        physical_mm: clock.physical_mm,
        source,
        count,
        detail,
        ois,
    })
}

impl Selection {
    pub(super) fn stage(&self, source: &Path, dest: &Path, cancel: &AtomicBool) -> Result<()> {
        ensure!(
            !self.ois.needs_review(),
            "OIS review: lens shifts cannot be represented in GCSV"
        );
        let mut out = BufWriter::new(
            fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(dest)?,
        );
        match &self.source {
            MotionSource::Sidecar { path, digest } => {
                let mut bytes = Vec::new();
                fs::File::open(path)?
                    .take(256 * 1024 * 1024 + 1)
                    .read_to_end(&mut bytes)?;
                ensure!(
                    mcraw4vulkan_core::geometry_evidence_identity(&bytes) == *digest,
                    "selected GCSV changed since admission"
                );
                out.write_all(&bytes)?;
            }
            MotionSource::Embedded { origin } => {
                let s = parse_clip(source)?
                    .read_motion(|| cancel.load(Ordering::Relaxed))?
                    .context("selected embedded gyro disappeared")?;
                writeln!(
                    out,
                    "GYROFLOW IMU LOG\nversion,1.3\nid,MotionCam\norientation,XYZ\nvendor,MotionCam\ntscale,0.000000001\ngscale,1\nascale,{}",
                    1. / 9.80665
                )?;
                writeln!(
                    out,
                    "t,gx,gy,gz{}",
                    if s.accel.is_empty() { "" } else { ",ax,ay,az" }
                )?;
                let mut j = 0;
                for (i, g) in s.gyro.iter().enumerate() {
                    if i % 1024 == 0 {
                        ensure!(!cancel.load(Ordering::Relaxed), "Export canceled.");
                    }
                    let [x, y, z] = g.axes;
                    write!(
                        out,
                        "{},{x},{y},{z}",
                        i128::from(g.timestamp_ns) - i128::from(*origin)
                    )?;
                    while j < s.accel.len() && s.accel[j].timestamp_ns < g.timestamp_ns {
                        j += 1;
                    }
                    if let Some(b) = s.accel.get(j) {
                        if b.timestamp_ns == g.timestamp_ns {
                            for v in b.axes {
                                write!(out, ",{v}")?;
                            }
                        } else if j > 0 {
                            let a = s.accel[j - 1];
                            let mix = delta_ns(g.timestamp_ns, a.timestamp_ns)
                                / delta_ns(b.timestamp_ns, a.timestamp_ns);
                            for k in 0..3 {
                                write!(
                                    out,
                                    ",{}",
                                    f64::from(a.axes[k]) * (1. - mix) + f64::from(b.axes[k]) * mix
                                )?;
                            }
                        }
                    }
                    writeln!(out)?;
                }
            }
        }
        out.flush()?;
        Ok(())
    }
}

pub(super) fn recovery_samples(
    path: &Path,
    frames: u64,
    fps: f64,
    cancel: &AtomicBool,
) -> Result<Vec<(f64, [f64; 3])>> {
    ensure!(
        fs::metadata(path)?.len() <= 8 * 1024 * 1024,
        "motion stream exceeds bounded recovery input"
    );
    Ok(
        read_sidecar(path, (frames - 1) as f64 / fps, 1. / fps, true, cancel)?
            .context("staged motion missing")?
            .rows,
    )
}
