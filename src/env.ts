import { homedir } from "node:os";
import { join } from "node:path";

export const SUPPORTED_HOST: readonly string[] = ["19.4.1"];

export const EXTENSION_NAME = "omp-autobio";
export const STATE_ENTRY_TYPE = "omp-autobio:state";
export const CONFIG_ENTRY_TYPE = "omp-autobio:config";

export const DEFAULT_CONFIG_PATH = join(homedir(), ".omp", "agent", "omp-autobio", "config.json");
export const CONFIG_PATH_ENV = "OMP_AUTOBIO_CONFIG";
export const WORKSPACE_CONFIG_REL = join(".omp", "autobio.json");
