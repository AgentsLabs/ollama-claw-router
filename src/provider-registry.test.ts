import { describe, expect, it } from "vitest";
import { ProviderRegistry, type RegistryCandidate } from "./provider-registry.js";

describe("ProviderRegistry", () => {
  it("falls back explicit Ollama local models to same-provider peers first", async () => {
    const registry = new ProviderRegistry({ includePaidModels: false });
    const discovered: RegistryCandidate[] = [
      {
        id: "ollama-local/qwen2.5-coder:32b",
        provider: "ollama-local",
        upstreamModel: "qwen2.5-coder:32b",
        baseUrl: "http://127.0.0.1:11434",
        pricingMode: "local",
        toolCalling: true,
        vision: false,
        reasoning: false,
        contextWindow: 32_000,
        benchmarkScore: 40,
        benchmarkLatencyMs: 1400,
      },
      {
        id: "ollama-local/llama3.3:70b",
        provider: "ollama-local",
        upstreamModel: "llama3.3:70b",
        baseUrl: "http://127.0.0.1:11434",
        pricingMode: "local",
        toolCalling: true,
        vision: false,
        reasoning: false,
        contextWindow: 32_000,
        benchmarkScore: 36,
        benchmarkLatencyMs: 1200,
      },
      {
        id: "ollama-cloud/deepseek-r1:free",
        provider: "ollama-cloud",
        upstreamModel: "deepseek-r1:free",
        baseUrl: "https://ollama.example.com",
        pricingMode: "free-cloud",
        toolCalling: true,
        vision: false,
        reasoning: true,
        contextWindow: 64_000,
        benchmarkScore: 45,
        benchmarkLatencyMs: 1500,
      },
    ];
    registry.seedDiscoveredForTests(discovered);

    const chain = await registry.explicitFallbackChain(
      "ollama-local/qwen2.5-coder:32b",
      {
        hasTools: true,
        hasVision: false,
        estimatedTotalTokens: 8_000,
        excludeList: new Set<string>(),
      },
      "MEDIUM",
    );

    expect(chain[0]).toBe("ollama-local/qwen2.5-coder:32b");
    expect(chain[1]).toBe("ollama-local/llama3.3:70b");
    expect(chain[2]).toBe("ollama-cloud/deepseek-r1:free");
  });

  it("prefers local over free-cloud and paid in ranked candidates", async () => {
    const registry = new ProviderRegistry({ includePaidModels: true });
    const discovered: RegistryCandidate[] = [
      {
        id: "ollama-cloud/qwen2.5-coder:free",
        provider: "ollama-cloud",
        upstreamModel: "qwen2.5-coder:free",
        baseUrl: "https://ollama.example.com",
        pricingMode: "free-cloud",
        toolCalling: true,
        vision: false,
        reasoning: false,
        contextWindow: 32_000,
        benchmarkScore: 44,
        benchmarkLatencyMs: 1200,
      },
      {
        id: "ollama-local/qwen2.5-coder:32b",
        provider: "ollama-local",
        upstreamModel: "qwen2.5-coder:32b",
        baseUrl: "http://127.0.0.1:11434",
        pricingMode: "local",
        toolCalling: true,
        vision: false,
        reasoning: false,
        contextWindow: 32_000,
        benchmarkScore: 40,
        benchmarkLatencyMs: 1400,
      },
    ];
    registry.seedDiscoveredForTests(discovered);

    const ranked = await registry.rankedCandidates(
      "MEDIUM",
      {
        SIMPLE: { primary: "google/gemini-2.5-flash", fallback: [] },
        MEDIUM: { primary: "moonshot/kimi-k2.5", fallback: [] },
        COMPLEX: { primary: "google/gemini-3.1-pro", fallback: [] },
        REASONING: { primary: "xai/grok-4-1-fast-reasoning", fallback: [] },
      },
      {
        hasTools: true,
        hasVision: false,
        estimatedTotalTokens: 4_000,
        excludeList: new Set<string>(),
      },
    );

    expect(ranked[0]?.id).toBe("ollama-local/qwen2.5-coder:32b");
    expect(ranked[1]?.id).toBe("ollama-cloud/qwen2.5-coder:free");
  });
});
