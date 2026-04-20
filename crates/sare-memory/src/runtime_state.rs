use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum RuntimeRole {
    Daemon,
    Web,
    Cli,
}

impl RuntimeRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            RuntimeRole::Daemon => "daemon",
            RuntimeRole::Web => "web",
            RuntimeRole::Cli => "cli",
        }
    }
}

impl std::str::FromStr for RuntimeRole {
    type Err = ();
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "daemon" => Ok(Self::Daemon),
            "web" => Ok(Self::Web),
            "cli" => Ok(Self::Cli),
            _ => Err(()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RuntimeStatus {
    pub role: RuntimeRole,
    pub healthy: bool,
    pub updated_at: DateTime<Utc>,
    pub pid: Option<i64>,
    pub code_version: String,
    pub status: String,
    #[serde(default)]
    pub payload: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RuntimeHeartbeat {
    pub role: RuntimeRole,
    pub pid: Option<i64>,
    pub code_version: String,
    pub status: String,
    pub healthy: bool,
    pub updated_at: DateTime<Utc>,
    #[serde(default)]
    pub payload: Value,
}
