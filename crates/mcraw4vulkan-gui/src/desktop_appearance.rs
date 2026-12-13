use egui::Theme;
use mundy::{ColorScheme, Interest, Preferences, Subscription};

pub(crate) struct Change(pub Option<Theme>);

pub(crate) fn start(events: sdl2::EventSubsystem) -> Result<Subscription, String> {
    events.register_custom_event::<Change>()?;
    let sender = events.event_sender();
    Ok(Preferences::subscribe(
        Interest::ColorScheme,
        move |prefs| {
            let theme = match prefs.color_scheme {
                ColorScheme::Light => Some(Theme::Light),
                ColorScheme::Dark => Some(Theme::Dark),
                _ => None,
            };
            let _ = sender.push_custom_event(Change(theme));
        },
    ))
}
