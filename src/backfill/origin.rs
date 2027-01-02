//! Reads a document's origin out of what is already stored: its source label, title, metadata and
//! first lines. Only forms that say what they are count: a mail header, a channel name, a dated
//! meeting header. Everything else stays empty, because a wrong key brings unrelated documents
//! into an answer and a missing one only leaves them out.

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use sqlx::types::chrono::{DateTime, NaiveDate, Utc};

use crate::db::documents::Origin;
use crate::ingest::{
    MAX_ITEM_KEY_CHARS, MAX_ORIGIN_KEY_CHARS, MAX_ORIGIN_LABEL_CHARS, origin_time, origin_time_text,
};

/// The label of every source this does not know.
const OTHER: &str = "other";
/// First lines in which a dated header may stand.
const HEADER_LINES: usize = 8;

pub(super) struct Inferred {
    /// The source type the report counts the document under.
    pub source_type: &'static str,
    pub origin: Origin,
}

/// The origin of one stored document. `lead` is the start of its text; `metadata` wins over what
/// the text says, field by field.
pub(super) fn infer(
    source: &str,
    source_id: Option<&str>,
    title: Option<&str>,
    metadata: &Map<String, Value>,
    lead: &str,
) -> Inferred {
    let title = title.unwrap_or("").trim();
    let (source_type, read) = match source.trim().to_lowercase().as_str() {
        "slack" => ("slack", slack(title)),
        "gmail" => ("gmail", mail(lead)),
        "fireflies" => ("fireflies", dated("meeting", meeting_date(lead))),
        "google_drive" => ("google_drive", dated("document", date_line(lead))),
        "confluence" => ("confluence", dated("page", date_line(lead))),
        "hubspot" => ("hubspot", record(title)),
        "jira" => ("jira", dated("issue", None)),
        "linear" => ("linear", dated("issue", None)),
        // a title and a description do not tell a pull request from an issue
        "github" => ("github", Origin::default()),
        _ => (OTHER, Origin::default()),
    };
    let named = from_metadata(metadata, source_id.is_some());
    Inferred {
        source_type,
        origin: Origin {
            kind: named.kind.or(read.kind),
            origin_at: named.origin_at.or(read.origin_at),
            author: named.author.or(read.author),
            container_key: named.container_key.or(read.container_key),
            thread_key: named.thread_key.or(read.thread_key),
            parent_item_key: named.parent_item_key,
            sequence: named.sequence,
        },
    }
}

/// The origin fields a caller stored in `metadata`, or in its `attributes`, under their own names.
/// A value that would not pass as a request is left out.
fn from_metadata(metadata: &Map<String, Value>, has_source: bool) -> Origin {
    let attributes = metadata.get("attributes").and_then(Value::as_object);
    let value = |name: &str| {
        metadata
            .get(name)
            .or_else(|| attributes.and_then(|a| a.get(name)))
    };
    let text = |name: &str, max: usize| bounded(value(name)?.as_str()?, max);
    Origin {
        kind: text("kind", MAX_ORIGIN_LABEL_CHARS),
        origin_at: text("origin_at", MAX_ORIGIN_LABEL_CHARS)
            .and_then(|t| origin_time(&t))
            .map(origin_time_text),
        author: text("author", MAX_ORIGIN_LABEL_CHARS),
        container_key: text("container_key", MAX_ORIGIN_KEY_CHARS),
        thread_key: text("thread_key", MAX_ORIGIN_KEY_CHARS),
        parent_item_key: text("parent_item_key", MAX_ITEM_KEY_CHARS).filter(|_| has_source),
        sequence: value("sequence").and_then(Value::as_i64),
    }
}

fn bounded(text: &str, max: usize) -> Option<String> {
    let text = text.trim();
    (!text.is_empty() && text.chars().count() <= max).then(|| text.to_string())
}

fn dated(kind: &str, at: Option<DateTime<Utc>>) -> Origin {
    Origin {
        kind: Some(kind.to_string()),
        origin_at: at.map(origin_time_text),
        ..Origin::default()
    }
}

/// A chat export is titled with its channel (`team-harbour`), or with its file: the thread's Unix
/// time and a slug, sometimes under the channel's folder (`slack/team-harbour/1750000000-x.json`).
fn slack(title: &str) -> Origin {
    let (folder, file) = match title.strip_prefix("slack/").and_then(|t| t.split_once('/')) {
        Some((channel, file)) => (Some(channel), file),
        None => (None, title),
    };
    let started = file
        .strip_suffix(".json")
        .and_then(|name| name.split_once('-'))
        .filter(|(seconds, _)| seconds.len() == 10)
        .and_then(|(seconds, _)| seconds.parse().ok())
        .and_then(|seconds| DateTime::from_timestamp(seconds, 0));
    let channel = folder.or_else(|| {
        started
            .is_none()
            .then(|| title.strip_prefix('#').unwrap_or(title))
    });
    Origin {
        container_key: channel
            .filter(|c| is_channel(c))
            .map(|c| format!("slack:{c}")),
        ..dated("chat", started)
    }
}

/// Slack's own rule for a channel name, less names that carry an id.
fn is_channel(name: &str) -> bool {
    let digits = name.bytes().filter(u8::is_ascii_digit).count();
    (1..=80).contains(&name.len())
        && digits < 6
        && name.bytes().any(|b| b.is_ascii_lowercase())
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_'))
}

/// A CRM record is titled with the company, which other records of the same company share.
fn record(title: &str) -> Origin {
    let name = title.to_lowercase();
    Origin {
        container_key: bounded(&name, MAX_ORIGIN_KEY_CHARS - 10).map(|n| format!("hubspot:{n}")),
        ..dated("company", None)
    }
}

/// A mail starts with its header, plain or as the first string of a printed list whose line breaks
/// are escaped. The first message of the document gives the author and date.
fn mail(lead: &str) -> Origin {
    let mut origin = dated("email", None);
    let listed = ["[\"", "['"]
        .iter()
        .find_map(|open| lead.strip_prefix(open));
    let header = match listed {
        Some(text) => text
            .replace("\\\\n", "\n")
            .replace("\\n", "\n")
            .replace("\\\"", "\"")
            .replace("\\'", "'"),
        None => lead.to_string(),
    };
    let mut fields: Vec<(String, String)> = Vec::new();
    for line in header.lines() {
        let Some((name, value)) = line.split_once(':') else {
            break;
        };
        let name = name.to_lowercase();
        if !matches!(
            name.as_str(),
            "from" | "to" | "cc" | "bcc" | "date" | "subject" | "reply-to"
        ) {
            break;
        }
        fields.push((name, value.trim().to_string()));
    }
    let field = |name: &str| {
        fields
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    };
    let Some(from) = field("from").filter(|f| f.contains('@')) else {
        return origin;
    };
    origin.author = bounded(from, MAX_ORIGIN_LABEL_CHARS);
    origin.origin_at = field("date").and_then(mail_time).map(origin_time_text);
    origin.thread_key = field("subject").and_then(|s| mail_thread(s, from, field("to")?));
    origin
}

/// Mails with one subject between the same people are one conversation. Either alone is not: many
/// people write "Follow-up".
fn mail_thread(subject: &str, from: &str, to: &str) -> Option<String> {
    let mut subject = subject.trim().to_lowercase();
    while let Some(rest) = ["re:", "fw:", "fwd:"]
        .iter()
        .find_map(|p| subject.strip_prefix(p))
    {
        subject = rest.trim_start().to_string();
    }
    let mut people: Vec<String> = [from, to]
        .iter()
        .flat_map(|list| list.split([',', '<', '>', ' ', ';']))
        .filter(|word| word.contains('@'))
        .map(str::to_lowercase)
        .collect();
    people.sort();
    people.dedup();
    if subject.is_empty() || people.len() < 2 {
        return None;
    }
    let digest = Sha256::digest(format!("{subject}\n{}", people.join("\n")).as_bytes());
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    Some(format!("mail:{hex}"))
}

/// A mail's date with its offset. The weekday is dropped: it adds nothing, and a wrong one would
/// make the parser refuse the date. A time without an offset is not a moment, so it is not used.
fn mail_time(text: &str) -> Option<DateTime<Utc>> {
    let text = match text.split_once(", ") {
        Some((day, rest)) if day.len() == 3 => rest,
        _ => text,
    };
    // `... -0700 (PDT)`
    let text = text.split(" (").next().unwrap_or(text).trim();
    let with_offset = |format: &str| DateTime::parse_from_str(text, format).ok();
    origin_time(text).or_else(|| {
        DateTime::parse_from_rfc2822(text)
            .ok()
            .or_else(|| with_offset("%Y-%m-%d %H:%M:%S %z"))
            .or_else(|| with_offset("%Y-%m-%d %H:%M %z"))
            .and_then(|t| origin_time(&t.to_rfc3339()))
    })
}

/// The day in a transcript's `Meeting header`, on that line or on a `Date:` line under it.
fn meeting_date(lead: &str) -> Option<DateTime<Utc>> {
    let first = lead.lines().next()?;
    let (name, rest) = first.split_once(':')?;
    if !name.eq_ignore_ascii_case("meeting header") {
        return None;
    }
    let rest = rest.trim();
    day(rest.strip_prefix("Date: ").unwrap_or(rest)).or_else(|| date_line(lead))
}

/// The day of the first `Date:` line among the document's first lines.
fn date_line(lead: &str) -> Option<DateTime<Utc>> {
    lead.lines().take(HEADER_LINES).find_map(|line| {
        let line = line.strip_prefix("- ").unwrap_or(line);
        day(line.strip_prefix("Date: ")?)
    })
}

/// The date `text` starts with, as its midnight in UTC. The hour after it is left out: its zone is
/// often only a local name (`PT`). A second date makes it a range or an agenda, not a day.
fn day(text: &str) -> Option<DateTime<Utc>> {
    let (date, rest) = text.split_at_checked(10)?;
    let ends = rest.is_empty() || rest.starts_with([' ', ',', '|']);
    let ranged = rest.split([' ', ',']).any(|word| {
        word.get(..10)
            .is_some_and(|w| NaiveDate::parse_from_str(w, "%Y-%m-%d").is_ok())
    });
    // chrono also reads `2026-3-4 ...`; ten characters with a zero-padded month are the ISO form
    let iso = date.bytes().enumerate().all(|(i, b)| match i {
        4 | 7 => b == b'-',
        _ => b.is_ascii_digit(),
    });
    (ends && iso && !ranged).then(|| origin_time(date))?
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(source: &str, title: &str, lead: &str) -> Origin {
        infer(source, Some("s"), Some(title), &Map::new(), lead).origin
    }

    fn at(o: &Origin) -> Option<&str> {
        o.origin_at.as_deref()
    }

    #[test]
    fn a_chat_is_in_the_channel_it_is_titled_with() {
        let o = read("slack", "team-harbour", "ines: the crane is back");
        assert_eq!(o.container_key.as_deref(), Some("slack:team-harbour"));
        assert_eq!((o.kind.as_deref(), at(&o)), (Some("chat"), None));
        assert_eq!(
            read("Slack", "#team-harbour", "").container_key.as_deref(),
            Some("slack:team-harbour")
        );
        for title in [
            "",
            "Crane plan",
            "1750000000",
            "doc_0f3a9c1b2d4e5f60",
            "the crane is back.",
        ] {
            let o = read("slack", title, "ines: hello");
            assert_eq!(o.container_key, None, "{title}");
        }
    }

    #[test]
    fn a_chat_file_name_gives_the_time_and_its_folder_the_channel() {
        let o = read("slack", "1750000000-crane-back.json", "");
        assert_eq!(at(&o), Some("2025-06-15T15:06:40.000000Z"));
        assert_eq!(o.container_key, None, "a file name is no channel");
        let o = read("slack", "slack/team-harbour/1750000000-crane-back.json", "");
        assert_eq!(o.container_key.as_deref(), Some("slack:team-harbour"));
        assert!(at(&o).is_some());
    }

    #[test]
    fn a_mail_header_gives_author_date_and_thread_in_every_printed_form() {
        let plain = "From: Ines Duarte <ines@quay.example>\nTo: Tom Berg <tom@tide.example>\n\
                     Date: Tue, 3 Mar 2026 09:12:00 -0700\nSubject: Berth plan\n\nHi Tom,";
        let first = read("gmail", "Berth plan", plain);
        assert_eq!(
            first.author.as_deref(),
            Some("Ines Duarte <ines@quay.example>")
        );
        assert_eq!(at(&first), Some("2026-03-03T16:12:00.000000Z"));
        assert!(first.thread_key.is_some());
        let escaped = plain.replace('\n', "\\n");
        for listed in [
            format!("[\"{escaped}\"]"),
            format!("['{escaped}']"),
            format!("[\"{}\"]", plain.replace('\n', "\\\\n")),
        ] {
            assert_eq!(read("gmail", "Berth plan", &listed), first, "{listed}");
        }
        // the answer: the other direction, a wrong weekday, another date form
        let answer = "From: Tom Berg <tom@tide.example>\nTo: ines@quay.example\n\
                      Date: 2026-03-04 08:00 +0100\nSubject: Re: Berth plan\n\nThanks";
        let answer = read("gmail", "Re: Berth plan", answer);
        assert_eq!(answer.thread_key, first.thread_key);
        assert_eq!(at(&answer), Some("2026-03-04T07:00:00.000000Z"));
        let wrong_day = plain.replace("Tue", "Fri");
        assert_eq!(at(&read("gmail", "", &wrong_day)), at(&first));
        // the same subject between other people is another conversation
        let others = plain.replace("tom@tide.example", "ana@tide.example");
        assert_ne!(read("gmail", "", &others).thread_key, first.thread_key);
    }

    #[test]
    fn a_mail_without_a_clear_header_only_has_its_kind() {
        let kind_only = dated("email", None);
        for lead in [
            "",
            "Hi Tom, from: me to: you",
            "messages:\n- From: ines@quay.example",
            "From: the harbour office\nDate: 2026-03-03T10:00:00Z",
            "[1, 2]",
        ] {
            assert_eq!(read("gmail", "Berth plan", lead), kind_only, "{lead}");
        }
        // a time without an offset is not a moment; one address is not a conversation
        let o = read(
            "gmail",
            "",
            "From: ines@quay.example\nTo: ines@quay.example\nDate: 2026-03-03 10:00\nSubject: x",
        );
        assert_eq!((at(&o), &o.thread_key), (None, &None));
    }

    #[test]
    fn a_meeting_has_the_day_of_its_header() {
        for lead in [
            "Meeting header: 2026-03-05 15:00 UTC | Duration: ~60m",
            "Meeting header:\nDate: 2026-03-05\nStart: 14:30 PT",
            "Meeting header:\n- Date: 2026-03-05\n- Duration: 1h",
            "meeting header: Date: 2026-03-05 15:00 PT",
        ] {
            let o = read("fireflies", "Quay review", lead);
            assert_eq!(at(&o), Some("2026-03-05T00:00:00.000000Z"), "{lead}");
            assert_eq!(o.kind.as_deref(), Some("meeting"));
        }
        for lead in [
            "summary:\nThe quay opens on Date: 2026-03-05",
            "Meeting header:\nDate: next Thursday",
            "Meeting header:\nDate: 2026-13-05",
        ] {
            assert_eq!(at(&read("fireflies", "Quay review", lead)), None, "{lead}");
        }
    }

    #[test]
    fn a_document_has_the_day_of_a_date_line_but_not_of_a_range_or_a_sentence() {
        for source in ["google_drive", "confluence"] {
            let o = read(source, "Quay notes", "Quay notes\nDate: 2026-03-05\nBody");
            assert_eq!(at(&o), Some("2026-03-05T00:00:00.000000Z"));
            for lead in [
                "Date: 2026-03-05 to 2026-03-07",
                "Due Date: 2026-03-05",
                "Date: 05/03/2026",
                "Date: 2026-03-05T",
                "1\n2\n3\n4\n5\n6\n7\n8\nDate: 2026-03-05",
            ] {
                assert_eq!(at(&read(source, "Quay notes 2026-01-01", lead)), None);
            }
        }
    }

    #[test]
    fn a_crm_record_is_kept_under_its_company() {
        let o = read("hubspot", "Quay & Tide Ltd", "notes:\nwants a pilot");
        assert_eq!(o.container_key.as_deref(), Some("hubspot:quay & tide ltd"));
        assert_eq!(read("hubspot", " ", "").container_key, None);
    }

    #[test]
    fn trackers_and_unknown_sources_say_no_more_than_they_do() {
        for source in ["jira", "linear"] {
            let o = read(source, "QUAY-12 crane stuck", "description:\nauthor: x");
            assert_eq!(o, dated("issue", None));
        }
        for source in ["github", "wiki", "notes/2026-03-05.md", ""] {
            let lead = "From: ines@quay.example\nDate: 2026-03-05";
            assert_eq!(read(source, "team-harbour", lead), Origin::default());
        }
    }

    #[test]
    fn metadata_names_win_and_bad_values_are_left_out() {
        let metadata = serde_json::json!({
            "thread_key": " t-9 ", "origin_at": "yesterday", "sequence": 4,
            "parent_item_key": "p", "author": "", "kind": 3,
            "attributes": {"container_key": "yard", "thread_key": "ignored"}
        });
        let metadata = metadata.as_object().unwrap();
        let got = infer("slack", Some("s"), Some("team-harbour"), metadata, "").origin;
        let want = Origin {
            kind: Some("chat".to_string()),
            container_key: Some("yard".to_string()),
            thread_key: Some("t-9".to_string()),
            parent_item_key: Some("p".to_string()),
            sequence: Some(4),
            ..Origin::default()
        };
        assert_eq!(got, want);
        let sourceless = infer("x", None, None, metadata, "").origin;
        assert_eq!(sourceless.parent_item_key, None, "needs a source_id");
    }
}
