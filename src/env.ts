import { homedir } from "node:os";
import { join } from "node:path";

export const SUPPORTED_HOST: readonly string[] = ["19.8.14"];

export const EXTENSION_NAME = "omp-autobio";
export const STATE_ENTRY_TYPE = "omp-autobio:state";
export const CONFIG_ENTRY_TYPE = "omp-autobio:config";
export const ARCHIVE_ANCHOR_ENTRY_TYPE = "omp-autobio:archive-anchor";
export const AUTOBIO_RESUME_CUSTOM_TYPE = "autobio-resume";
export const AUTOBIO_NUDGE_CUSTOM_TYPE = "autobio-nudge";
export const AUTOBIO_PIN_CUSTOM_TYPE = "autobio-pin";
export const SUMMARIZE_RANGE_EVENT = "omp-autobio:summarize-range";
export const IDENTITY_CHANGED_EVENT = "omp-autobio:identity-changed";
export const GET_IDENTITY_EVENT = "omp-autobio:get-identity";
export const DEFAULT_CONFIG_PATH = join(homedir(), ".omp", "agent", "omp-autobio", "config.json");
export const CONFIG_PATH_ENV = "OMP_AUTOBIO_CONFIG";
export const WORKSPACE_CONFIG_REL = join(".omp", "autobio.json");
