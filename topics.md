# Topics covered

One line per published series: `- <date> | <domain> | <format> | <title> | <slug>`

- 2026-12-15 | Agents and harnesses | deep-dive | Exactly-once tool calls in agent loops | exactly-once-tool-calls
- 2026-12-15 | Retrieval and knowledge | landscape | Chunking for retrieval: what each strategy cuts, and what it costs | chunking-strategies-compared
- 2026-12-15 | Agents and harnesses | deep-dive | Context compaction: what agent harnesses throw away when the window fills | context-compaction-in-agent-harnesses
- 2026-12-15 | Agents and harnesses | landscape | ReAct, plan-and-execute, replanning: what each agent loop costs and how it fails | agent-loop-architectures-compared
- 2026-12-15 | Agents and harnesses | deep-dive | Multi-agent fan-out: why sub-agents duplicate work and overwrite each other | multi-agent-fan-out-conflicts
- 2026-12-15 | Inference and serving | deep-dive | Speculative decoding: where the speedup comes from, and when it turns into a slowdown | speculative-decoding-explained
- 2026-12-15 | Security and guardrails | deep-dive | Indirect prompt injection: how tool results and MCP servers hijack agents, and which defences hold | indirect-prompt-injection-agents
- 2026-12-15 | Model architecture | deep-dive | Rotary position embeddings, and how PI, NTK scaling and YaRN stretch them | rope-context-extension
- 2026-12-15 | Evaluation and benchmarks | deep-dive | LLM-as-judge biases: position, length and self-preference, and how to correct for them | llm-as-judge-biases
- 2026-12-15 | Training and post-training | paper | DPO from first principles: deriving it from the RLHF objective, and where it parts ways with PPO | dpo-from-first-principles
- 2026-12-15 | Reasoning and test-time compute | deep-dive | Self-consistency and best-of-n: how much each extra sample buys, and where the curve flattens | self-consistency-best-of-n
- 2026-12-15 | AI infrastructure | deep-dive | What limits LLM training throughput: data, tensor, pipeline and expert parallelism, and what each costs in communication | training-parallelism-limits
- 2026-12-15 | Multimodal | deep-dive | How vision-language models turn an image into tokens: patches, projectors, resamplers and dynamic resolution | vision-language-image-tokens
- 2026-12-15 | Alignment and interpretability | paper | Sparse autoencoders for interpretability: how they pull features out of superposition, and what they still miss | sparse-autoencoders-interpretability
- 2026-12-15 | Production case studies | case-study | How a production coding agent is built: the loop, the tools, the context and the evaluation, from published engineering material | production-coding-agent-case-study
- 2026-12-15 | Retrieval and knowledge | build | Hybrid search: BM25 plus dense retrieval, and how reciprocal rank fusion and score normalization merge them | hybrid-search-bm25-dense-fusion
- 2026-12-15 | Inference and serving | deep-dive | PagedAttention and KV cache memory: fragmentation, block tables, prefix sharing and eviction | pagedattention-kv-cache
- 2026-12-15 | Security and guardrails | landscape | Sandboxing agents that run code: containers vs gVisor vs microVMs, and which escape paths each one blocks | sandboxing-code-running-agents
- 2026-12-15 | Agents and harnesses | deep-dive | Choosing a harness and context strategy for a complex agent system: compaction, notes, session resets or sub-agents | choosing-harness-context-strategy
- 2026-12-15 | Model architecture | deep-dive | Mixture-of-experts routing: top-k gating, load-balancing losses, expert capacity and dropped tokens | moe-routing-load-balancing
- 2026-12-15 | Evaluation and benchmarks | benchmark | Benchmark contamination: how test sets leak into training data, how leaks are detected, and how much they inflate scores | benchmark-contamination
- 2026-12-15 | Training and post-training | deep-dive | RL with verifiable rewards: how GRPO-style training works for math and code, and what reward hacking looks like there | rlvr-grpo-reward-hacking
- 2026-12-15 | Reasoning and test-time compute | paper | Process reward models vs outcome reward models: checking each reasoning step or only the final answer | process-vs-outcome-reward-models
- 2026-12-15 | AI infrastructure | build | GPU memory math for serving: weights, KV cache and activations, worked through for Llama 3.1 8B and 70B | gpu-memory-math-for-serving
- 2026-12-15 | Multimodal | deep-dive | How speech models stream: chunked encoders, latency budgets, and the end-of-turn problem | how-speech-models-stream
- 2026-12-15 | Alignment and interpretability | landscape | Reward hacking and specification gaming in RL-trained models: documented cases and how they are detected | reward-hacking-specification-gaming
- 2026-12-15 | Production case studies | case-study | Scaling a RAG system in production: what broke and what fixed it at DoorDash, with LinkedIn's retrieval lesson | rag-in-production-case-study
- 2026-12-15 | Retrieval and knowledge | deep-dive | Rerankers: cross-encoders vs late interaction (ColBERT), and the latency and recall trade-off of each | rerankers-cross-encoders-vs-colbert
- 2026-12-15 | Inference and serving | deep-dive | Prefill/decode disaggregation: why the two phases want different hardware, and the cost of moving the KV cache between them | prefill-decode-disaggregation
- 2026-12-15 | Security and guardrails | deep-dive | Supply-chain risk in models and agent tools: pickle loading, poisoned weights, malicious MCP servers and skills | supply-chain-risk-models-agent-tools
- 2026-12-15 | Model architecture | paper | State-space and hybrid models: how Mamba-style selective scans work, and why hybrids keep some attention layers | state-space-and-hybrid-models
- 2026-12-15 | Evaluation and benchmarks | build | Building an eval suite for an agent: task design, graders, variance across runs, and how many samples you need | building-an-agent-eval-suite
- 2026-12-15 | Training and post-training | deep-dive | Knowledge distillation for LLMs: logit vs sequence-level distillation, and what the student actually inherits | knowledge-distillation-for-llms
- 2026-12-15 | Reasoning and test-time compute | paper | When test-time compute beats a bigger model: the compute-optimal inference results and their caveats | when-test-time-compute-beats-a-bigger-model
- 2026-12-15 | AI infrastructure | deep-dive | LLM observability: what to trace in an agent run, sampling strategies, and cost attribution per request | llm-observability
- 2026-12-15 | Multimodal | landscape | Document understanding: OCR pipelines vs end-to-end VLMs for PDFs, tables and forms | document-understanding-ocr-vs-vlms
