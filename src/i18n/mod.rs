//! Central runtime localization infrastructure.
//!
//! User-facing UI text lives in versioned Fluent resources under `locales/`.
//! Rust code addresses messages by stable kebab-case keys instead of owning
//! presentation wording. Scientific values, units, paths, backend process
//! output, and diagnostic details remain untranslated data arguments.

use std::sync::{OnceLock, RwLock};

use fluent_bundle::{FluentArgs, FluentResource, concurrent::FluentBundle};
use unic_langid::LanguageIdentifier;

const EN_US_RESOURCES: &[&str] = &[
    include_str!("../../locales/en-US/core.ftl"),
    include_str!("../../locales/en-US/app.ftl"),
    include_str!("../../locales/en-US/presentation.ftl"),
    include_str!("../../locales/en-US/backend.ftl"),
    include_str!("../../locales/en-US/persistence.ftl"),
    include_str!("../../locales/en-US/domain.ftl"),
    include_str!("../../locales/en-US/session.ftl"),
    include_str!("../../locales/en-US/simulation.ftl"),
    include_str!("../../locales/en-US/settings.ftl"),
];

/// Runtime locales currently supported by the application.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Locale {
    /// English as used by the authoritative development UI.
    #[default]
    EnglishUnitedStates,
}

impl Locale {
    /// Canonical BCP-47-style identifier used in diagnostics and future preferences.
    pub const fn identifier(self) -> &'static str {
        match self {
            Self::EnglishUnitedStates => "en-US",
        }
    }

    fn resources(self) -> &'static [&'static str] {
        match self {
            Self::EnglishUnitedStates => EN_US_RESOURCES,
        }
    }
}

/// Error produced while compiling the embedded Fluent resources.
#[derive(Debug, thiserror::Error)]
pub enum LocalizationError {
    /// A resource failed Fluent syntax parsing or duplicate-key insertion.
    #[error("embedded Fluent resource {resource_index} for {locale} is invalid: {details}")]
    InvalidResource {
        /// Resource order within the locale resource list.
        resource_index: usize,
        /// Locale being compiled.
        locale: &'static str,
        /// Parser/adder detail.
        details: String,
    },
}

/// Compiled localization bundle for one locale.
pub struct Localizer {
    bundle: FluentBundle<FluentResource>,
}

impl Localizer {
    /// Compiles the embedded resources for `locale`.
    pub fn new(locale: Locale) -> Result<Self, LocalizationError> {
        let locale_id: LanguageIdentifier = locale
            .identifier()
            .parse()
            .expect("embedded locale identifiers must be valid");
        let mut bundle = FluentBundle::new_concurrent(vec![locale_id]);
        // Do not insert Unicode isolate marks into every interpolated value;
        // arguments are scientific/UI data rather than markup.
        bundle.set_use_isolating(false);
        for (resource_index, source) in locale.resources().iter().enumerate() {
            let resource =
                FluentResource::try_new((*source).to_owned()).map_err(|(_, errors)| {
                    LocalizationError::InvalidResource {
                        resource_index,
                        locale: locale.identifier(),
                        details: format!("{errors:?}"),
                    }
                })?;
            bundle
                .add_resource(resource)
                .map_err(|errors| LocalizationError::InvalidResource {
                    resource_index,
                    locale: locale.identifier(),
                    details: format!("duplicate or invalid message entries: {errors:?}"),
                })?;
        }
        Ok(Self { bundle })
    }

    /// Formats a message without arguments.
    pub fn text(&self, key: &str) -> String {
        self.text_with_args(key, None)
    }

    /// Formats a message with Fluent arguments.
    pub fn text_with_args(&self, key: &str, args: Option<&FluentArgs<'_>>) -> String {
        let Some(message) = self.bundle.get_message(key) else {
            return missing_key_text(key);
        };
        let Some(pattern) = message.value() else {
            return missing_key_text(key);
        };
        let mut errors = Vec::new();
        let formatted = self.bundle.format_pattern(pattern, args, &mut errors);
        if errors.is_empty() {
            formatted.into_owned()
        } else {
            // Partial output could silently omit units, provenance, or safety
            // caveats, so malformed/missing arguments produce a visible defect.
            format!("⟦broken i18n message: {key}⟧")
        }
    }
}

/// Visible, deterministic missing-key fallback.
pub fn missing_key_text(key: &str) -> String {
    format!("⟦missing i18n key: {key}⟧")
}

fn global_localizer() -> &'static RwLock<Localizer> {
    static LOCALIZER: OnceLock<RwLock<Localizer>> = OnceLock::new();
    LOCALIZER.get_or_init(|| {
        RwLock::new(
            Localizer::new(Locale::default())
                .expect("embedded default Fluent resources must compile"),
        )
    })
}

/// Formats a default-locale message without arguments.
pub fn tr(key: &str) -> String {
    global_localizer()
        .read()
        .expect("localization RwLock poisoned")
        .text(key)
}

/// Formats a default-locale message with Fluent arguments.
pub fn tr_args(key: &str, args: &FluentArgs<'_>) -> String {
    global_localizer()
        .read()
        .expect("localization RwLock poisoned")
        .text_with_args(key, Some(args))
}

/// Constructs Fluent arguments with less repetitive call-site syntax.
#[macro_export]
macro_rules! i18n_args {
    ($($name:literal => $value:expr),* $(,)?) => {{
        let mut args = ::fluent_bundle::FluentArgs::new();
        $(args.set($name, $value);)*
        args
    }};
}

/// Replaces the process-global locale.
pub fn set_global_locale(locale: Locale) -> Result<(), LocalizationError> {
    let replacement = Localizer::new(locale)?;
    *global_localizer()
        .write()
        .expect("localization RwLock poisoned") = replacement;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_locale_is_en_us() {
        assert_eq!(Locale::default().identifier(), "en-US");
    }

    #[test]
    fn simple_message_is_loaded_from_embedded_fluent_resource() {
        assert_eq!(tr("app-title"), "interactive-qc");
    }

    #[test]
    fn parameterized_message_substitutes_values_without_isolation_marks() {
        let args = i18n_args!("name" => "Ada", "count" => 2);
        assert_eq!(
            tr_args("parameterized-test-message", &args),
            "Hello, Ada; you have 2 item(s)."
        );
    }

    #[test]
    fn missing_key_is_visible_deterministic_and_non_panicking() {
        assert_eq!(
            tr("definitely-not-a-real-key"),
            "⟦missing i18n key: definitely-not-a-real-key⟧"
        );
    }

    #[test]
    fn missing_parameter_is_a_broken_message_not_partial_scientific_text() {
        let args = i18n_args!("name" => "Ada");
        assert_eq!(
            tr_args("parameterized-test-message", &args),
            "⟦broken i18n message: parameterized-test-message⟧"
        );
    }

    #[test]
    fn all_embedded_resources_compile_without_duplicate_keys() {
        Localizer::new(Locale::EnglishUnitedStates).expect("embedded resources compile");
    }

    fn rust_sources(root: &std::path::Path, output: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(root).expect("read source directory") {
            let path = entry.expect("directory entry").path();
            if path.is_dir() {
                rust_sources(&path, output);
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                output.push(path);
            }
        }
    }

    fn literal_keys_after_marker(source: &str, marker: &str) -> Vec<String> {
        let mut keys = Vec::new();
        let mut search_start = 0;
        while let Some(relative_position) = source[search_start..].find(marker) {
            let position = search_start + relative_position;
            let invocation_boundary = position == 0
                || !source[..position]
                    .chars()
                    .next_back()
                    .is_some_and(|character| character.is_ascii_alphanumeric() || character == '_');
            let after = &source[position + marker.len()..];
            if let Some(end) = after.find('"') {
                if invocation_boundary {
                    keys.push(after[..end].to_owned());
                }
                search_start = position + marker.len() + end + 1;
            } else {
                break;
            }
        }
        keys
    }

    #[test]
    fn every_static_translation_key_used_in_rust_sources_exists_in_the_catalog() {
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut files = Vec::new();
        rust_sources(&manifest.join("src"), &mut files);
        let localizer = Localizer::new(Locale::default()).expect("catalog compiles");
        let mut missing = Vec::new();
        let mut simple_keys = std::collections::BTreeSet::new();
        let mut argument_keys = std::collections::BTreeSet::new();

        for file in files {
            // This module intentionally uses a nonexistent key to test the
            // missing-key fallback, so it is not part of the production scan.
            if file.ends_with(std::path::Path::new("src").join("i18n").join("mod.rs")) {
                continue;
            }
            let source = std::fs::read_to_string(&file).expect("read Rust source");
            for key in literal_keys_after_marker(&source, "tr(\"") {
                simple_keys.insert(key);
            }
            for key in literal_keys_after_marker(&source, "tr_args(\"") {
                argument_keys.insert(key);
            }
        }

        for key in simple_keys.iter().chain(argument_keys.iter()) {
            if localizer.bundle.get_message(key).is_none() {
                missing.push(key.clone());
            }
        }
        assert!(
            missing.is_empty(),
            "translation keys used in Rust but missing from Fluent catalog: {missing:?}"
        );

        let catalog_has_placeholder = |key: &str| {
            EN_US_RESOURCES.iter().any(|resource| {
                let mut in_requested_entry = false;
                resource.lines().any(|line| {
                    let starts_entry =
                        !line.starts_with(char::is_whitespace) && line.contains(" = ");
                    if starts_entry {
                        in_requested_entry = line
                            .split_once(" = ")
                            .is_some_and(|(entry_key, _)| entry_key.trim() == key);
                    }
                    in_requested_entry && line.contains("{ $")
                })
            })
        };
        let parameterized_but_called_without_args = simple_keys
            .iter()
            .filter(|key| !argument_keys.contains(*key) && catalog_has_placeholder(key))
            .collect::<Vec<_>>();
        assert!(
            parameterized_but_called_without_args.is_empty(),
            "parameterized Fluent messages called through tr() instead of tr_args(): {parameterized_but_called_without_args:?}"
        );
    }

    #[test]
    fn catalog_keys_are_stable_kebab_case_and_values_do_not_use_rust_format_holes() {
        for resource in EN_US_RESOURCES {
            for line in resource.lines() {
                let trimmed = line.trim_start();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                if let Some((key, _)) = trimmed.split_once(" = ") {
                    assert!(
                        key.chars().enumerate().all(|(index, character)| {
                            character.is_ascii_lowercase()
                                || character == '-'
                                || (index > 0 && character.is_ascii_digit())
                        }),
                        "Fluent key is not lowercase kebab-case: {key}"
                    );
                }
                assert!(
                    !trimmed.contains("{}") && !trimmed.contains("{:"),
                    "catalog line appears to contain an unconverted Rust format placeholder: {trimmed}"
                );
            }
        }
    }

    #[test]
    fn catalog_interpolations_use_explicit_fluent_variables() {
        for resource in EN_US_RESOURCES {
            for line in resource.lines() {
                let trimmed = line.trim_start();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                for (index, _) in trimmed.match_indices('{') {
                    let after = trimmed[index + 1..].trim_start();
                    assert!(
                        after.starts_with('$'),
                        "catalog interpolation must use an explicit Fluent variable like {{ $value }}: {trimmed}"
                    );
                    let variable_end = after[1..]
                        .find(|character: char| {
                            !(character.is_ascii_lowercase()
                                || character.is_ascii_digit()
                                || character == '-')
                        })
                        .map(|end| end + 1)
                        .unwrap_or(after.len());
                    let variable = &after[1..variable_end];
                    assert!(
                        variable
                            .chars()
                            .next()
                            .is_some_and(|character| { character.is_ascii_lowercase() })
                            && variable.chars().all(|character| {
                                character.is_ascii_lowercase()
                                    || character.is_ascii_digit()
                                    || character == '-'
                            }),
                        "Fluent variable is not lowercase kebab-case: {variable} in {trimmed}"
                    );
                }
            }
        }
    }

    #[test]
    fn catalog_keys_are_used_in_rust_sources_or_are_explicit_locale_metadata() {
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut files = Vec::new();
        rust_sources(&manifest.join("src"), &mut files);
        let sources = files
            .into_iter()
            .map(|file| std::fs::read_to_string(file).expect("read Rust source"))
            .collect::<Vec<_>>()
            .join("\n");
        let metadata_keys = ["language-name-en-us"];
        let mut unused = Vec::new();
        for resource in EN_US_RESOURCES {
            for line in resource.lines() {
                let trimmed = line.trim_start();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                if let Some((key, _)) = trimmed.split_once(" = ") {
                    let quoted = format!("\"{key}\"");
                    if !metadata_keys.contains(&key) && !sources.contains(&quoted) {
                        unused.push(key.to_owned());
                    }
                }
            }
        }
        assert!(
            unused.is_empty(),
            "Fluent catalog keys not referenced by Rust sources or metadata allowlist: {unused:?}"
        );
    }

    fn catalog_entry_bodies() -> std::collections::BTreeMap<String, String> {
        let mut entries = std::collections::BTreeMap::new();
        for resource in EN_US_RESOURCES {
            let mut current_key = None::<String>;
            for line in resource.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                if !line.starts_with(char::is_whitespace) {
                    if let Some((key, value)) = line.split_once(" = ") {
                        let key = key.trim().to_owned();
                        entries.insert(key.clone(), value.trim().to_owned());
                        current_key = Some(key);
                    } else {
                        current_key = None;
                    }
                } else if let Some(key) = &current_key {
                    entries
                        .get_mut(key)
                        .expect("continuation belongs to a known entry")
                        .push(' ');
                    entries
                        .get_mut(key)
                        .expect("continuation belongs to a known entry")
                        .push_str(trimmed);
                }
            }
        }
        entries
    }

    fn fluent_variables(pattern: &str) -> std::collections::BTreeSet<String> {
        let mut variables = std::collections::BTreeSet::new();
        for (index, _) in pattern.match_indices('{') {
            let after = pattern[index + 1..].trim_start();
            if let Some(variable) = after.strip_prefix('$') {
                let name = variable
                    .chars()
                    .take_while(|character| character.is_ascii_alphanumeric() || *character == '-')
                    .collect::<String>();
                if !name.is_empty() {
                    variables.insert(name);
                }
            }
        }
        variables
    }

    fn skip_whitespace(source: &str, mut position: usize) -> usize {
        while source
            .as_bytes()
            .get(position)
            .is_some_and(|byte| byte.is_ascii_whitespace())
        {
            position += 1;
        }
        position
    }

    fn skip_string_literal(source: &str, start: usize) -> Option<usize> {
        if source.as_bytes().get(start) != Some(&b'"') {
            return None;
        }
        let mut position = start + 1;
        while position < source.len() {
            match source.as_bytes()[position] {
                b'\\' => position += 2,
                b'"' => return Some(position + 1),
                _ => position += 1,
            }
        }
        None
    }

    fn matching_parenthesis(source: &str, open_position: usize) -> Option<usize> {
        if source.as_bytes().get(open_position) != Some(&b'(') {
            return None;
        }
        let mut depth = 1usize;
        let mut position = open_position + 1;
        while position < source.len() {
            match source.as_bytes()[position] {
                b'"' => {
                    position = skip_string_literal(source, position)?;
                    continue;
                }
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(position);
                    }
                }
                _ => {}
            }
            position += 1;
        }
        None
    }

    fn direct_i18n_argument_names(body: &str) -> std::collections::BTreeSet<String> {
        let mut names = std::collections::BTreeSet::new();
        let mut position = 0;
        while let Some(relative_quote) = body[position..].find('"') {
            let quote = position + relative_quote;
            let Some(end) = skip_string_literal(body, quote) else {
                break;
            };
            let after = skip_whitespace(body, end);
            if body[after..].starts_with("=>") {
                names.insert(body[quote + 1..end - 1].to_owned());
            }
            position = end;
        }
        names
    }

    fn direct_tr_args_invocations(
        source: &str,
    ) -> Vec<(String, std::collections::BTreeSet<String>)> {
        let mut invocations = Vec::new();
        let mut search_start = 0;
        while let Some(relative_position) = source[search_start..].find("tr_args(") {
            let marker = search_start + relative_position;
            search_start = marker + "tr_args(".len();
            let boundary = marker == 0
                || !source[..marker]
                    .chars()
                    .next_back()
                    .is_some_and(|character| character.is_ascii_alphanumeric() || character == '_');
            if !boundary {
                continue;
            }
            let mut position = skip_whitespace(source, marker + "tr_args(".len());
            if source.as_bytes().get(position) != Some(&b'"') {
                continue;
            }
            let Some(key_end) = skip_string_literal(source, position) else {
                continue;
            };
            let key = source[position + 1..key_end - 1].to_owned();
            position = skip_whitespace(source, key_end);
            if !source[position..].starts_with(',') {
                continue;
            }
            position = skip_whitespace(source, position + 1);
            if !source[position..].starts_with('&') {
                continue;
            }
            position = skip_whitespace(source, position + 1);
            for prefix in ["crate::", "interactive_qc::"] {
                if source[position..].starts_with(prefix) {
                    position += prefix.len();
                    break;
                }
            }
            if !source[position..].starts_with("i18n_args!") {
                continue;
            }
            position = skip_whitespace(source, position + "i18n_args!".len());
            if source.as_bytes().get(position) != Some(&b'(') {
                continue;
            }
            let Some(close) = matching_parenthesis(source, position) else {
                continue;
            };
            invocations.push((
                key,
                direct_i18n_argument_names(&source[position + 1..close]),
            ));
        }
        invocations
    }

    #[test]
    fn direct_parameterized_call_sites_supply_exactly_the_catalog_placeholders() {
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut files = Vec::new();
        rust_sources(&manifest.join("src"), &mut files);
        let catalog = catalog_entry_bodies();
        let mut mismatches = Vec::new();

        for file in files {
            // The intentionally missing-parameter behavior test lives in this
            // module, so it is exempt from the production call-site scan.
            if file.ends_with(std::path::Path::new("src").join("i18n").join("mod.rs")) {
                continue;
            }
            let source = std::fs::read_to_string(&file).expect("read Rust source");
            for (key, supplied) in direct_tr_args_invocations(&source) {
                let Some(body) = catalog.get(&key) else {
                    continue;
                };
                let required = fluent_variables(body);
                if required != supplied {
                    mismatches.push(format!(
                        "{}: key {key} requires {required:?} but call site supplies {supplied:?}",
                        file.display()
                    ));
                }
            }
        }

        assert!(
            mismatches.is_empty(),
            "direct tr_args call-site placeholder mismatches:\n{}",
            mismatches.join("\n")
        );
    }
}
