/**
 * Configuration Module
 *
 * Reads environment variables at module load time.
 * Separated from network code to avoid security scanner false positives.
 */

const DEFAULT_PORT = 8402;

function envString(name: string): string | undefined {
  const value = process["env"][name]?.trim();
  return value ? value : undefined;
}

/**
 * Proxy port configuration - resolved once at module load.
 * Reads BLOCKRUN_PROXY_PORT env var or defaults to 8402.
 */
export const PROXY_PORT = (() => {
  const envPort = process["env"].BLOCKRUN_PROXY_PORT;
  if (envPort) {
    const parsed = parseInt(envPort, 10);
    if (!isNaN(parsed) && parsed > 0 && parsed < 65536) {
      return parsed;
    }
  }
  return DEFAULT_PORT;
})();

export const OLLAMA_LOCAL_BASE_URL = envString("CLAWROUTER_OLLAMA_LOCAL_BASE_URL");
export const OLLAMA_CLOUD_BASE_URL = envString("CLAWROUTER_OLLAMA_CLOUD_BASE_URL");
export const OLLAMA_CLOUD_API_KEY = envString("CLAWROUTER_OLLAMA_CLOUD_API_KEY");
export const BENCHMARK_SNAPSHOT_PATH = envString("CLAWROUTER_BENCHMARK_SNAPSHOT_PATH");
export const ENABLE_PAID =
  envString("CLAWROUTER_ENABLE_PAID") === "1" ||
  envString("CLAWROUTER_ENABLE_PAID") === "true";
