//! Report shape returned by every importer.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ImportReport {
    pub records_seen: usize,
    pub records_imported: usize,
    pub records_skipped: usize,
    pub sections: Vec<SectionReport>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct SectionReport {
    pub name: String,
    pub seen: usize,
    pub imported: usize,
    pub skipped: usize,
}

impl ImportReport {
    pub fn add_section(&mut self, section: SectionReport) {
        self.records_seen += section.seen;
        self.records_imported += section.imported;
        self.records_skipped += section.skipped;
        self.sections.push(section);
    }
}
