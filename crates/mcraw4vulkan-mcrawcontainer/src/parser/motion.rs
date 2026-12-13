use super::{DecodeError, ParsedClip, read_array_at, read_vec_at};

#[derive(Clone, Copy, Debug)]
pub struct MotionSample {
    pub timestamp_ns: i64,
    pub axes: [f32; 3],
}

#[derive(Debug)]
pub struct MotionStreams {
    pub gyro: Vec<MotionSample>,
    pub accel: Vec<MotionSample>,
}

/// Summary of validated lens-position samples, in sensor pixels.
#[derive(Clone, Copy, Debug)]
pub struct OisShifts {
    pub count: usize,
    pub peak_px: f64,
    pub varies: bool,
}

fn invalid(reason: &str) -> DecodeError {
    DecodeError::InvalidIndex(format!("MotionCam motion: {reason}"))
}

impl ParsedClip {
    /// Validate index entries against the physical walk before following any target.
    /// Other consumers can still decode pictures with damaged optional telemetry.
    pub fn read_motion(
        &self,
        cancelled: impl Fn() -> bool,
    ) -> Result<Option<MotionStreams>, DecodeError> {
        let mut gyro = Vec::new();
        if !self.read_motion_track(8, &cancelled, |s| gyro.push(s))? {
            return Ok(None);
        }
        if gyro.len() < 2 {
            return Err(invalid("gyro index has fewer than two samples"));
        }
        let mut accel = Vec::new();
        self.read_motion_track(12, &cancelled, |s| accel.push(s))?;
        Ok(Some(MotionStreams { gyro, accel }))
    }

    /// A missing or unsupported gyroscope does not establish whether the lens moved.
    pub fn read_ois(&self, cancelled: impl Fn() -> bool) -> Result<Option<OisShifts>, DecodeError> {
        let mut shifts = OisShifts {
            count: 0,
            peak_px: 0.,
            varies: false,
        };
        let mut first = None;
        if !self.read_motion_track(10, &cancelled, |sample| {
            let [x, y, _] = sample.axes;
            shifts.count += 1;
            shifts.peak_px = shifts.peak_px.max(f64::from(x).hypot(f64::from(y)));
            shifts.varies |= *first.get_or_insert((x, y)) != (x, y);
        })? {
            return Ok(None);
        }
        if shifts.count == 0 {
            return Err(invalid("advertised OIS index is empty"));
        }
        Ok(Some(shifts))
    }

    fn read_motion_track(
        &self,
        kind: u32,
        cancelled: &impl Fn() -> bool,
        mut visit: impl FnMut(MotionSample),
    ) -> Result<bool, DecodeError> {
        let records = self
            .motion_records
            .as_deref()
            .ok_or_else(|| invalid("ancillary items were not inspected"))?;
        let stride = if kind == 10 { 16 } else { 24 };
        let mut indexes = records.iter().filter(|r| r.0 == kind);
        let chunks: Vec<_> = records.iter().filter(|r| r.0 == kind + 1).collect();
        let Some(&(_, index, len)) = indexes.next() else {
            if chunks.is_empty() {
                return Ok(false);
            }
            return Err(invalid("sample chunks without stream index"));
        };
        if indexes.next().is_some() || len < 8 {
            return Err(invalid("duplicate or truncated stream index"));
        }
        let header = read_array_at::<8>(&self.file, index + 8)?;
        let count = stream_count(header)?;
        if count != chunks.len() || u64::from(len) != 8 + 16 * count as u64 {
            return Err(invalid("index length or physical chunk count mismatch"));
        }
        let mut seen = vec![false; count];
        let mut last = None;
        let mut total = 0usize;
        for i in 0..count {
            if cancelled() {
                return Err(DecodeError::PreparationCancelled);
            }
            let entry = read_array_at::<16>(&self.file, index + 16 + 16 * i as u64)?;
            let pos = u64::from_le_bytes(entry[..8].try_into().unwrap());
            let first = i64::from_le_bytes(entry[8..].try_into().unwrap());
            let j = chunks
                .binary_search_by_key(&pos, |r| r.1)
                .map_err(|_| invalid("index target is not a walked motion chunk"))?;
            let len = chunks[j].2 as usize;
            if std::mem::replace(&mut seen[j], true) || len < 8 {
                return Err(invalid("duplicate target or short sample chunk"));
            }
            let n = stream_count(read_array_at::<8>(&self.file, pos + 8)?)?;
            total = total
                .checked_add(n)
                .ok_or_else(|| invalid("sample count overflow"))?;
            if n == 0 || total > 8_000_000 || len as u64 != 8 + n as u64 * stride as u64 {
                return Err(invalid("unsupported sample count or chunk layout"));
            }
            let bytes = read_vec_at(&self.file, pos + 16, len - 8)?;
            for (k, raw) in bytes.chunks_exact(stride).enumerate() {
                let t = i64::from_le_bytes(raw[..8].try_into().unwrap());
                if (k == 0 && t != first) || last.is_some_and(|v| t <= v) {
                    return Err(invalid("sample clock or index timestamp mismatch"));
                }
                last = Some(t);
                let mut axes = [0.; 3];
                for (axis, v) in axes.iter_mut().zip(raw[8..].chunks_exact(4)) {
                    *axis = f32::from_le_bytes(v.try_into().unwrap());
                    if !axis.is_finite() {
                        return Err(invalid("nonfinite motion sample"));
                    }
                }
                let sample = MotionSample {
                    timestamp_ns: t,
                    axes,
                };
                visit(sample);
            }
        }
        Ok(true)
    }
}

fn stream_count(header: [u8; 8]) -> Result<usize, DecodeError> {
    if header[..4] != 1u32.to_le_bytes() {
        return Err(invalid("unsupported motion stream version"));
    }
    Ok(u32::from_le_bytes(header[4..].try_into().unwrap()) as usize)
}
