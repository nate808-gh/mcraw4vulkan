//! One measured telephoto projection after stock autosync rejects every window.
//! A global translation is a local angular approximation only at small fields of view.
use super::*;
use std::io::BufRead;

#[derive(Debug)]
pub(in crate::movie_export) struct Recovery {
    pub initial: String,
    pub description: String,
    lag_ms: f64,
}

pub(super) fn verify_solution(
    offsets: &Value,
    frames: u64,
    fps: f64,
    recovery: &Recovery,
) -> Result<()> {
    // The caller has checked the full offset map, drift and rational job cadence.
    let frame_ms = 1000. / fps;
    let duration_ms = frames as f64 * frame_ms;
    let last_picture_ms = (frames - 1) as f64 * frame_ms;
    let mut first = f64::INFINITY;
    let mut last = f64::NEG_INFINITY;
    for (key, offset) in offsets.as_object().context("missing recovery offsets")? {
        let offset_ms = offset.as_f64().context("invalid recovery offset")?;
        ensure!(
            (offset_ms - recovery.lag_ms).abs() <= frame_ms,
            "fresh offsets do not confirm the independent picture-to-gyro timing estimate"
        );
        let picture_ms = key.parse::<i64>()? as f64 / 1000. + offset_ms;
        if (-frame_ms..=last_picture_ms + frame_ms).contains(&picture_ms) {
            // Endpoint tolerance admits a nearby window, but only actual picture
            // time can contribute to the distance between two distinct windows.
            let inside = picture_ms.clamp(0., last_picture_ms);
            first = first.min(inside);
            last = last.max(inside);
        }
    }
    ensure!(
        last - first >= duration_ms / 2.,
        "recovery needs two in-picture sync windows spanning at least half the delivered movie"
    );
    Ok(())
}

type Vector = [f64; 2];
type Tracks = [Option<Vector>; 5]; // whole picture and four quadrants
type Imu = Vec<(f64, Vector)>;

fn percentile(v: &mut [f64], fraction: f64) -> f64 {
    let index = ((v.len() - 1) as f64 * fraction).round() as usize;
    *v.select_nth_unstable_by(index, f64::total_cmp).1
}

fn frame_tracks(line: &str, width: usize, height: usize) -> Result<Tracks> {
    let mut groups: [[Vec<f64>; 2]; 5] = Default::default();
    for sample in line.split("(LM ").skip(1) {
        let mut fields = sample.split_whitespace();
        let mut number =
            || -> Result<i32> { Ok(fields.next().context("short optical track")?.parse()?) };
        let vector = [f64::from(number()?), f64::from(number()?)];
        let (x, y) = (usize::try_from(number()?)?, usize::try_from(number()?)?);
        ensure!(x < width && y < height, "track outside analysis raster");
        let quadrant = 1 + usize::from(x >= width / 2) + 2 * usize::from(y >= height / 2);
        for index in [0, quadrant] {
            for (axis, v) in groups[index].iter_mut().zip(vector) {
                axis.push(v);
            }
        }
    }
    Ok(groups.map(|mut v| {
        (v[0].len() >= 3).then(|| [percentile(&mut v[0], 0.5), percentile(&mut v[1], 0.5)])
    }))
}

fn integrate(rows: &[(f64, [f64; 3])]) -> Imu {
    let mut out = Vec::with_capacity(rows.len());
    let mut theta = [0.; 2];
    out.push((0., theta));
    for w in rows.windows(2) {
        let dt = w[1].0 - w[0].0;
        for (k, t) in theta.iter_mut().enumerate() {
            *t += dt * 0.5 * (w[0].1[k] + w[1].1[k]);
        }
        out.push((w[1].0 - rows[0].0, theta));
    }
    out
}

fn angle_at(imu: &Imu, t: f64) -> Option<Vector> {
    let j = imu.partition_point(|g| g.0 < t);
    if j == 0 {
        return (t == 0.).then_some(imu[0].1);
    }
    let &(b, y) = imu.get(j)?;
    let (a, x) = imu[j - 1];
    let f = (t - a) / (b - a);
    Some(std::array::from_fn(|k| x[k] + (y[k] - x[k]) * f))
}

fn rotation(imu: &Imu, i: usize, dt: f64, lag: f64) -> Option<Vector> {
    let t = i as f64 * dt - lag;
    let b = angle_at(imu, t)?;
    let a = angle_at(imu, t - dt)?;
    Some([b[0] - a[0], b[1] - a[1]])
}

fn fit(tr: &[Tracks], imu: &Imu, dt: f64, lag: f64) -> Option<(f64, Vector)> {
    let mut sums = [[0.; 5]; 2];
    let mut cross = 0.;
    let mut n = 0.;
    for (i, track) in tr
        .iter()
        .enumerate()
        .take(3 * tr.len() / 4)
        .skip(tr.len() / 4)
    {
        let (Some(v), Some(a)) = (track[0], rotation(imu, i, dt, lag)) else {
            continue;
        };
        n += 1.;
        cross += a[0] * a[1];
        for k in 0..2 {
            for (sum, value) in
                sums[k]
                    .iter_mut()
                    .zip([a[k], v[k], a[k] * a[k], v[k] * v[k], a[k] * v[k]])
            {
                *sum += value;
            }
        }
    }
    if n < 0.4 * tr.len() as f64 {
        return None;
    }
    // A single diagonal pan cannot independently identify the two angular scales.
    let covariance = cross - sums[0][0] * sums[1][0] / n;
    let variance = sums.map(|s| s[2] - s[0] * s[0] / n);
    if covariance * covariance >= 0.9f64.powi(2) * variance[0] * variance[1] {
        return None;
    }
    let mut corr = 1.0_f64;
    let mut slope = [0.; 2];
    for (k, [a, v, aa, vv, av]) in sums.into_iter().enumerate() {
        let c = (av - a * v / n) / ((aa - a * a / n) * (vv - v * v / n)).sqrt();
        if !c.is_finite() || !((k == 0 && c < 0.) || (k == 1 && c > 0.)) {
            return None;
        }
        corr = corr.min(c.abs());
        slope[k] = av / aa;
    }
    Some((corr, slope))
}

fn estimate(tr: &[Tracks], imu: &Imu, dt: f64, cancel: &AtomicBool) -> Result<(Vector, f64)> {
    let start = std::time::Instant::now();
    let mut scan = Vec::new();
    for lag_ms in -2500_i32..=2500 {
        ensure!(!cancel.load(Ordering::Relaxed), "Export canceled.");
        if let Some((score, slopes)) = fit(tr, imu, dt, f64::from(lag_ms) / 1000.) {
            scan.push((score, slopes, lag_ms));
        }
    }
    let by_score = |a: &&(f64, Vector, i32), b: &&(f64, Vector, i32)| a.0.total_cmp(&b.0);
    let &(score, f, lag_ms) = scan
        .iter()
        .max_by(by_score)
        .context("insufficient two-axis rotation")?;
    let rival = scan
        .iter()
        .filter(|candidate| f64::from(candidate.2.abs_diff(lag_ms)) >= 3000. * dt)
        .max_by(by_score);
    tracing::info!(
        lag_ms,
        score,
        rival_lag_ms = rival.map(|r| r.2),
        rival_score = rival.map(|r| r.0),
        search_ms = start.elapsed().as_secs_f64() * 1000.,
        "Projection recovery lag search"
    );
    ensure!(
        score >= 0.95,
        "weak picture-to-gyro match ({score:.5} at {lag_ms} ms)"
    );
    if let Some(&(other_score, _, other_ms)) = rival {
        ensure!(
            other_score < score - 0.08,
            "ambiguous picture-to-gyro match ({score:.5} at {lag_ms} ms, {other_score:.5} at {other_ms} ms)"
        );
    }
    let lag = f64::from(lag_ms) / 1000.;
    // Hold out both ends in time and require agreement in *every* quadrant.
    // This rejects subject-following, one-axis pans and unequal spatial responses.
    let quarter = tr.len() / 4;
    for start in [0, tr.len() - quarter] {
        for zone in 1..=4 {
            let mut before = Vec::new();
            let mut after = Vec::new();
            for (i, frame) in tr.iter().enumerate().skip(start).take(quarter) {
                if let (Some(v), Some(a)) = (frame[zone], rotation(imu, i, dt, lag)) {
                    before.push(v[0].hypot(v[1]));
                    after.push((v[0] - a[0] * f[0]).hypot(v[1] - a[1] * f[1]));
                }
            }
            ensure!(
                before.len() * 4 >= quarter * 3 && !before.is_empty(),
                "insufficient withheld background coverage"
            );
            let raw = percentile(&mut before, 0.9);
            let residual = percentile(&mut after, 0.9);
            ensure!(
                raw >= 2. && residual <= 0.5 * raw,
                "withheld picture motion does not confirm the estimated projection"
            );
        }
    }
    Ok((f.map(f64::abs), lag))
}

pub(in crate::movie_export) fn attempt(
    files: &mut JobFiles,
    settings: &ProjectSettings,
    config: &RunnerConfig,
    initial: &str,
) -> Result<(ProjectSettings, ExportProcess, Recovery)> {
    let lens = &settings.lens;
    let facts = &files.job.facts;
    let w = f64::from(facts.width);
    let h = f64::from(facts.height);
    let selected = &files.job.project().context("missing project job")?.motion;
    ensure!(
        !selected.ois.needs_review()
            && !matches!(
                selected.ois.mode,
                motion::OisMode::On | motion::OisMode::Mixed
            ),
        "projection recovery cannot account for OIS"
    );
    ensure!(
        (96..=1200).contains(&files.job.frames)
            && settings.readout == 0.
            && lens["distortion_model"] == "opencv_standard"
            && lens["digital_lens"].is_null()
            && lens["crop"].is_null()
            && lens["interpolations"].is_null()
            && lens["asymmetrical"] != true
            && lens["input_horizontal_stretch"] == 1.
            && lens["input_vertical_stretch"] == 1.
            && ["calib_dimension", "orig_dimension", "output_dimension"]
                .iter()
                .all(|k| lens[*k]["w"] == facts.width && lens[*k]["h"] == facts.height),
        "unsupported capture length or lens geometry for a bounded projection estimate"
    );
    let old = &lens["fisheye_params"]["camera_matrix"];
    let old_f = [
        old[0][0].as_f64().context("missing fx")?,
        old[1][1].as_f64().context("missing fy")?,
    ];
    ensure!(
        old_f.iter().all(|f| *f > w * 3.) && w >= 720. && h <= w,
        "selected projection is outside the narrow-field recovery model"
    );
    let fps = facts.cadence.fps_num as f64 / facts.cadence.fps_den as f64;
    let rows = motion::recovery_samples(
        &files.directory.join("motion.gcsv"),
        files.job.frames,
        fps,
        &config.cancel,
    )?;
    verify_job_directory(files)?;
    let trackfile = files.directory.join("projection.trf");
    let _track_guard =
        fs::File::create_new(&trackfile).context("reserving owned optical track file")?;
    files.owns_projection_tracks = true;
    let height = (720. * h / w / 2.).round() as usize * 2;
    let mut cmd = ffmpeg_command(&config.ffmpeg, &config.producer);
    let filter = format!(
        "scale=720:{height},format=yuv420p,vidstabdetect=result=projection.trf:fileformat=ascii:shakiness=8:accuracy=15:mincontrast=0.05"
    );
    cmd.current_dir(&files.directory)
        .env("OMP_NUM_THREADS", "3")
        .args(["-nostdin", "-v", "error", "-threads", "4", "-i"])
        .arg(&files.video)
        .args([
            "-vf",
            &filter,
            "-filter_threads",
            "2",
            "-an",
            "-f",
            "null",
            "-",
        ]);
    checked(cmd, &config.cancel, Duration::from_secs(60))
        .context("measuring motion on the verified proxy")?;
    ensure!(
        fs::symlink_metadata(&trackfile)?.is_file()
            && fs::metadata(&trackfile)?.len() <= 32 * 1024 * 1024,
        "unsupported optical measurement file"
    );
    let mut tracks = Vec::new();
    for line in std::io::BufReader::new(fs::File::open(trackfile)?).lines() {
        let line = line?;
        if let Some(frame) = line.strip_prefix("Frame ") {
            ensure!(
                frame
                    .split_ascii_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    == Some(tracks.len() + 1)
                    && tracks.len() < files.job.frames as usize,
                "invalid optical frame sequence"
            );
            tracks.push(frame_tracks(frame, 720, height)?);
        }
    }
    ensure!(
        tracks.len() == files.job.frames as usize,
        "optical frame count mismatch"
    );
    let (f, lag) = estimate(&tracks, &integrate(&rows), 1. / fps, &config.cancel)?;
    let [fx, fy] = f.map(|x| x * w / 720.);
    ensure!(
        fx.min(fy) > 3. * w
            && (fx / fy - 1.).abs() < 0.12
            && old_f[0] > fx * 2.
            && old_f[1] > fy * 2.,
        "independent angular scale does not establish a large narrow-field projection discrepancy"
    );
    let mut settings = settings.clone();
    let description = format!(
        "Estimated centered rectilinear projection fx/fy {fx:.1}/{fy:.1} px (selected {:.1}/{:.1} px), principal point {:.1}/{:.1} px and assumed zero distortion.",
        old_f[0],
        old_f[1],
        w / 2.,
        h / 2.
    );
    let l = &mut settings.lens;
    l["name"] = json!(format!(
        "Estimated projection for {}",
        files
            .job
            .source
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
    ));
    l["calibrated_by"] = json!("mcraw4vulkan estimated projection");
    l["official"] = json!(false);
    l["num_images"] = json!(0);
    // Stock Gyroflow rejects a lens with an empty calibrator version.
    l["calibrator_version"] = json!(env!("CARGO_PKG_VERSION"));
    l["date"] = json!("");
    l["note"] = json!(format!(
        "{} Selected calibration: {}",
        description,
        lens["name"].as_str().unwrap_or("unnamed")
    ));
    l["fisheye_params"] =
        json!({"camera_matrix":[[fx,0,w/2.],[0,fy,h/2.],[0,0,1]],"distortion_coeffs":[0,0,0,0,0]});
    ensure!(!config.cancel.load(Ordering::Relaxed), "Export canceled.");
    // The first child's validated proposal stays inside the job. A new solve must
    // create its own project without importing that proposal or saved offsets.
    verify_job_directory(files)?;
    for (name, data) in [
        ("lens.json", serde_json::to_vec(l)?),
        (
            "settings.gyroflow",
            serde_json::to_vec(&preset(files, &settings)?)?,
        ),
    ] {
        let path = files.directory.join(name);
        fs::remove_file(&path)?;
        fs::File::create_new(path)?.write_all(&data)?;
    }
    fs::remove_file(files.video.with_extension("gyroflow"))?;
    ensure!(
        RecordingStamp::read(&files.job.source)? == files.job.project().unwrap().stamp,
        "recording changed before recovery solve"
    );
    ensure!(!config.cancel.load(Ordering::Relaxed), "Export canceled.");
    let child = project_command(files, &settings)?.spawn()?;
    let process = ExportProcess::capture(child, true, false)?;
    Ok((
        settings,
        process,
        Recovery {
            initial: initial.to_owned(),
            description,
            lag_ms: lag * 1000.,
        },
    ))
}
