import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import type { Tier, TierConfig } from "./router/types.js";
import {
  BLOCKRUN_MODELS,
  getModelContextWindow,
  isReasoningModel,
  supportsToolCalling,
  supportsVision,
} from "./models.js";

export type ProviderId = "blockrun" | "ollama-local" | "ollama-cloud";
export type PricingMode = "local" | "free-cloud" | "paid";

export type RegistryCandidate = {
  id: string;
  provider: ProviderId;
  upstreamModel: string;
  baseUrl?: string;
  apiKey?: string;
  pricingMode: PricingMode;
  toolCalling: boolean;
  vision: boolean;
  reasoning: boolean;
  contextWindow?: number;
  benchmarkScore: number;
  benchmarkLatencyMs: number;
};

type BenchmarkModelRecord = {
  model: string;
  provider: string;
  blockrun_latency_ms?: number;
  intelligence_index?: number;
  price_blended?: number;
};

type OllamaTagResponse = {
  models?: Array<{
    name?: string;
    model?: string;
    details?: {
      parameter_size?: string;
      family?: string;
      families?: string[];
    };
  }>;
};

type OpenAIModelResponse = {
  data?: Array<{
    id?: string;
    owned_by?: string;
  }>;
};

type ProviderRegistryOptions = {
  ollamaLocalBaseUrl?: string;
  ollamaCloudBaseUrl?: string;
  ollamaCloudApiKey?: string;
  benchmarkSnapshotPath?: string;
  includePaidModels?: boolean;
};

type CandidateFilters = {
  hasTools: boolean;
  hasVision: boolean;
  estimatedTotalTokens: number;
  excludeList: Set<string>;
};

const DISCOVERY_TTL_MS = 60_000;
const OPENAI_API_HEADERS = {
  "content-type": "application/json",
};

const BENCHMARK_FALLBACKS = {
  quality: 18,
  latencyMs: 2_000,
};

function defaultBenchmark(): { score: number; latencyMs: number } {
  return { score: BENCHMARK_FALLBACKS.quality, latencyMs: BENCHMARK_FALLBACKS.latencyMs };
}

function normalizeBaseUrl(input?: string): string | undefined {
  if (!input) return undefined;
  return input.replace(/\/+$/, "");
}

function loadBenchmarkModels(snapshotPath?: string): BenchmarkModelRecord[] {
  const packageRoot = join(dirname(fileURLToPath(import.meta.url)), "..");
  const candidatePaths = [
    snapshotPath,
    process.env.CLAWROUTER_BENCHMARK_SNAPSHOT_PATH,
    join(packageRoot, "benchmark-merged.json"),
  ].filter((value): value is string => Boolean(value));

  for (const path of candidatePaths) {
    try {
      if (!existsSync(path)) continue;
      const parsed = JSON.parse(readFileSync(path, "utf8")) as { models?: BenchmarkModelRecord[] };
      if (Array.isArray(parsed.models)) return parsed.models;
    } catch {
      // Ignore malformed snapshots and fall through to the next source.
    }
  }

  return [];
}

function modelFamilyKey(modelId: string): string {
  const normalized = modelId.toLowerCase();

  if (normalized.includes("qwen") && normalized.includes("coder")) return "qwen-coder";
  if (normalized.includes("deepseek") && (normalized.includes("r1") || normalized.includes("reason")))
    return "deepseek-reasoner";
  if (normalized.includes("deepseek")) return "deepseek-chat";
  if (normalized.includes("llama")) return "llama";
  if (normalized.includes("mistral")) return "mistral";
  if (normalized.includes("gemma")) return "gemma";
  if (normalized.includes("phi")) return "phi";
  if (normalized.includes("glm")) return "glm";
  if (normalized.includes("nemotron")) return "nemotron";
  if (normalized.includes("codellama")) return "llama";

  return normalized.replace(/:.+$/, "");
}

function benchmarkAliasKey(modelId: string): string | undefined {
  const family = modelFamilyKey(modelId);
  const aliases: Record<string, string> = {
    "qwen-coder": "free/qwen3-coder-480b",
    "deepseek-reasoner": "deepseek/deepseek-reasoner",
    "deepseek-chat": "deepseek/deepseek-chat",
    llama: "free/llama-4-maverick",
    mistral: "free/mistral-large-3-675b",
    glm: "free/glm-4.7",
    nemotron: "free/nemotron-ultra-253b",
  };
  return aliases[family];
}

function inferToolSupport(modelId: string): boolean {
  const normalized = modelId.toLowerCase();
  if (normalized.includes("vision")) return false;
  return /qwen|deepseek|llama|mistral|phi|gemma|glm|codellama/.test(normalized);
}

function inferVisionSupport(modelId: string): boolean {
  const normalized = modelId.toLowerCase();
  return /vision|llava|bakllava|gemma3|moondream/.test(normalized);
}

function inferReasoningSupport(modelId: string): boolean {
  const normalized = modelId.toLowerCase();
  return /r1|reason|thinking|qwq/.test(normalized);
}

function inferContextWindow(modelId: string): number | undefined {
  const normalized = modelId.toLowerCase();
  if (normalized.includes("128k")) return 128_000;
  if (normalized.includes("64k")) return 64_000;
  if (normalized.includes("32k")) return 32_000;
  if (normalized.includes("16k")) return 16_000;
  return undefined;
}

function inferCloudFree(modelId: string): boolean {
  const normalized = modelId.toLowerCase();
  return (
    normalized.includes("free") ||
    normalized.includes("qwen") ||
    normalized.includes("llama") ||
    normalized.includes("mistral") ||
    normalized.includes("deepseek") ||
    normalized.includes("gemma")
  );
}

function benchmarkForModel(
  benchmarkModels: BenchmarkModelRecord[],
  modelId: string,
): { score: number; latencyMs: number } {
  const direct = benchmarkModels.find((entry) => entry.model === modelId);
  if (direct) {
    return {
      score: entryNumber(direct.intelligence_index, BENCHMARK_FALLBACKS.quality),
      latencyMs: entryNumber(direct.blockrun_latency_ms, BENCHMARK_FALLBACKS.latencyMs),
    };
  }

  const aliasId = benchmarkAliasKey(modelId);
  if (aliasId) {
    const alias = benchmarkModels.find((entry) => entry.model === aliasId);
    if (alias) {
      return {
        score: Math.max(
          1,
          entryNumber(alias.intelligence_index, BENCHMARK_FALLBACKS.quality) - 2,
        ),
        latencyMs: entryNumber(alias.blockrun_latency_ms, BENCHMARK_FALLBACKS.latencyMs),
      };
    }
  }

  return defaultBenchmark();
}

function entryNumber(value: number | undefined, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function tierBonus(tier: Tier, candidate: RegistryCandidate): number {
  if (tier === "REASONING") return candidate.reasoning ? 20 : -15;
  if (tier === "COMPLEX") return candidate.benchmarkScore >= 40 ? 10 : -5;
  if (tier === "MEDIUM") return candidate.benchmarkScore >= 28 ? 6 : 0;
  return candidate.benchmarkScore <= 38 ? 4 : -2;
}

function providerPriority(candidate: RegistryCandidate): number {
  if (candidate.pricingMode === "local") return 0;
  if (candidate.pricingMode === "free-cloud") return 1;
  return 2;
}

async function discoverOllamaModels(
  provider: "ollama-local" | "ollama-cloud",
  baseUrl: string,
  apiKey: string | undefined,
  benchmarkModels: BenchmarkModelRecord[],
): Promise<RegistryCandidate[]> {
  const headers: Record<string, string> = { ...OPENAI_API_HEADERS };
  if (apiKey) headers.authorization = `Bearer ${apiKey}`;

  try {
    const tagRes = await fetch(`${baseUrl}/api/tags`, { headers });
    if (tagRes.ok) {
      const payload = (await tagRes.json()) as OllamaTagResponse;
      return (payload.models ?? [])
        .map((model) => {
          const rawName = model.name ?? model.model;
          if (!rawName) return null;
          const benchmark = benchmarkForModel(benchmarkModels, rawName);
          const candidate: RegistryCandidate = {
            id: `${provider}/${rawName}`,
            provider,
            upstreamModel: rawName,
            baseUrl,
            apiKey,
            pricingMode:
              provider === "ollama-local" ? "local" : inferCloudFree(rawName) ? "free-cloud" : "paid",
            toolCalling: inferToolSupport(rawName),
            vision: inferVisionSupport(rawName),
            reasoning: inferReasoningSupport(rawName),
            contextWindow: inferContextWindow(rawName),
            benchmarkScore: benchmark.score,
            benchmarkLatencyMs: benchmark.latencyMs,
          };
          return candidate;
        })
        .filter((model): model is RegistryCandidate => model !== null);
    }
  } catch {
    // Fall through to OpenAI-compatible discovery.
  }

  try {
    const modelRes = await fetch(`${baseUrl}/v1/models`, { headers });
    if (!modelRes.ok) return [];
    const payload = (await modelRes.json()) as OpenAIModelResponse;
    return (payload.data ?? [])
      .map((model) => {
        const rawName = model.id;
        if (!rawName) return null;
        const benchmark = benchmarkForModel(benchmarkModels, rawName);
        const candidate: RegistryCandidate = {
          id: `${provider}/${rawName}`,
          provider,
          upstreamModel: rawName,
          baseUrl,
          apiKey,
          pricingMode:
            provider === "ollama-local" ? "local" : inferCloudFree(rawName) ? "free-cloud" : "paid",
          toolCalling: inferToolSupport(rawName),
          vision: inferVisionSupport(rawName),
          reasoning: inferReasoningSupport(rawName),
          contextWindow: inferContextWindow(rawName),
          benchmarkScore: benchmark.score,
          benchmarkLatencyMs: benchmark.latencyMs,
        };
        return candidate;
      })
      .filter((model): model is RegistryCandidate => model !== null);
  } catch {
    return [];
  }
}

export class ProviderRegistry {
  private readonly benchmarkModels: BenchmarkModelRecord[];
  private readonly options: Required<Omit<ProviderRegistryOptions, "benchmarkSnapshotPath">> & {
    benchmarkSnapshotPath?: string;
  };
  private discovered: RegistryCandidate[] = [];
  private lastRefresh = 0;

  constructor(options: ProviderRegistryOptions = {}) {
    this.options = {
      ollamaLocalBaseUrl: normalizeBaseUrl(options.ollamaLocalBaseUrl) ?? "http://127.0.0.1:11434",
      ollamaCloudBaseUrl: normalizeBaseUrl(options.ollamaCloudBaseUrl) ?? "",
      ollamaCloudApiKey: options.ollamaCloudApiKey ?? "",
      includePaidModels: options.includePaidModels ?? false,
      benchmarkSnapshotPath: options.benchmarkSnapshotPath,
    };
    this.benchmarkModels = loadBenchmarkModels(this.options.benchmarkSnapshotPath);
  }

  seedDiscoveredForTests(candidates: RegistryCandidate[]): void {
    this.discovered = candidates;
    this.lastRefresh = Date.now();
  }

  async refresh(force = false): Promise<void> {
    if (!force && Date.now() - this.lastRefresh < DISCOVERY_TTL_MS) return;

    const discovered: RegistryCandidate[] = [];
    const local = await discoverOllamaModels(
      "ollama-local",
      this.options.ollamaLocalBaseUrl,
      undefined,
      this.benchmarkModels,
    );
    discovered.push(...local);

    if (this.options.ollamaCloudBaseUrl) {
      const cloud = await discoverOllamaModels(
        "ollama-cloud",
        this.options.ollamaCloudBaseUrl,
        this.options.ollamaCloudApiKey || undefined,
        this.benchmarkModels,
      );
      discovered.push(
        ...cloud.filter((candidate) => candidate.pricingMode === "free-cloud" || this.options.includePaidModels),
      );
    }

    this.discovered = discovered;
    this.lastRefresh = Date.now();
  }

  async listModelIds(): Promise<string[]> {
    await this.refresh();
    return this.discovered.map((candidate) => candidate.id);
  }

  async getCandidate(modelId: string): Promise<RegistryCandidate | undefined> {
    await this.refresh();

    const direct = this.discovered.find((candidate) => candidate.id === modelId);
    if (direct) return direct;

    if (modelId.startsWith("ollama-local/") || modelId.startsWith("ollama-cloud/")) {
      const provider = modelId.startsWith("ollama-local/") ? "ollama-local" : "ollama-cloud";
      const upstreamModel = modelId.slice(provider.length + 1);
      const benchmark = benchmarkForModel(this.benchmarkModels, upstreamModel);
      return {
        id: modelId,
        provider,
        upstreamModel,
        baseUrl:
          provider === "ollama-local"
            ? this.options.ollamaLocalBaseUrl
            : this.options.ollamaCloudBaseUrl || undefined,
        apiKey: provider === "ollama-cloud" ? this.options.ollamaCloudApiKey || undefined : undefined,
        pricingMode:
          provider === "ollama-local"
            ? "local"
            : inferCloudFree(upstreamModel)
              ? "free-cloud"
              : "paid",
        toolCalling: inferToolSupport(upstreamModel),
        vision: inferVisionSupport(upstreamModel),
        reasoning: inferReasoningSupport(upstreamModel),
        contextWindow: inferContextWindow(upstreamModel),
        benchmarkScore: benchmark.score,
        benchmarkLatencyMs: benchmark.latencyMs,
      };
    }

    const normalized = modelId.replace(/^blockrun\//, "");
    const blockrunModel = BLOCKRUN_MODELS.find((model) => model.id === normalized);
    if (!blockrunModel) return undefined;

    const benchmark = benchmarkForModel(this.benchmarkModels, normalized);
    return {
      id: normalized,
      provider: "blockrun",
      upstreamModel: normalized,
      pricingMode: "paid",
      toolCalling: supportsToolCalling(normalized),
      vision: supportsVision(normalized),
      reasoning: isReasoningModel(normalized),
      contextWindow: getModelContextWindow(normalized),
      benchmarkScore: benchmark.score,
      benchmarkLatencyMs: benchmark.latencyMs,
    };
  }

  async rankedCandidates(
    tier: Tier,
    tierConfigs: Record<Tier, TierConfig>,
    filters: CandidateFilters,
  ): Promise<RegistryCandidate[]> {
    await this.refresh();

    const combined: RegistryCandidate[] = [...this.discovered];
    if (this.options.includePaidModels) {
      for (const modelId of [tierConfigs[tier].primary, ...tierConfigs[tier].fallback]) {
        const candidate = await this.getCandidate(modelId);
        if (candidate) combined.push(candidate);
      }
    }

    const unique = new Map<string, RegistryCandidate>();
    for (const candidate of combined) {
      if (filters.excludeList.has(candidate.id) || filters.excludeList.has(candidate.upstreamModel)) {
        continue;
      }
      if (filters.hasTools && !candidate.toolCalling) continue;
      if (filters.hasVision && !candidate.vision) continue;
      if (
        typeof candidate.contextWindow === "number" &&
        candidate.contextWindow < filters.estimatedTotalTokens * 1.1
      ) {
        continue;
      }
      if (candidate.pricingMode === "paid" && !this.options.includePaidModels) continue;
      if (!unique.has(candidate.id)) unique.set(candidate.id, candidate);
    }

    return [...unique.values()].sort((left, right) => {
      const providerDelta = providerPriority(left) - providerPriority(right);
      if (providerDelta !== 0) return providerDelta;

      const leftTierScore = left.benchmarkScore + tierBonus(tier, left);
      const rightTierScore = right.benchmarkScore + tierBonus(tier, right);
      if (leftTierScore !== rightTierScore) return rightTierScore - leftTierScore;

      return left.benchmarkLatencyMs - right.benchmarkLatencyMs;
    });
  }

  async explicitFallbackChain(
    modelId: string,
    filters: CandidateFilters,
    tier?: Tier,
    tierConfigs?: Record<Tier, TierConfig>,
  ): Promise<string[]> {
    await this.refresh();

    const requested = await this.getCandidate(modelId);
    if (!requested) return [modelId];

    const poolTier = tier ?? (requested.reasoning ? "REASONING" : "MEDIUM");
    const ranked = await this.rankedCandidates(
      poolTier,
      tierConfigs ?? {
        SIMPLE: { primary: modelId, fallback: [] },
        MEDIUM: { primary: modelId, fallback: [] },
        COMPLEX: { primary: modelId, fallback: [] },
        REASONING: { primary: modelId, fallback: [] },
      },
      filters,
    );

    const sameProvider = ranked.filter(
      (candidate) => candidate.provider === requested.provider && candidate.id !== requested.id,
    );
    const crossProvider = ranked.filter(
      (candidate) => candidate.provider !== requested.provider && candidate.id !== requested.id,
    );

    return [requested.id, ...sameProvider.map((candidate) => candidate.id), ...crossProvider.map((candidate) => candidate.id)];
  }
}
