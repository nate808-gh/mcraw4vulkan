use std::{env, ffi::OsStr, path::PathBuf};

pub(crate) fn candidate_paths(
    absolute_paths: &[PathBuf],
    library_path_env: Option<&OsStr>,
    library_names: &[&str],
) -> Vec<PathBuf> {
    let mut candidates = absolute_paths.to_vec();
    if let Some(value) = library_path_env {
        candidates.extend(
            env::split_paths(value)
                .flat_map(|dir| library_names.iter().map(move |name| dir.join(name))),
        );
    }
    candidates
}

pub(crate) fn absolute_path(parts: &[&str]) -> PathBuf {
    let mut path = PathBuf::from(std::path::MAIN_SEPARATOR.to_string());
    for part in parts {
        path.push(part);
    }
    path
}
