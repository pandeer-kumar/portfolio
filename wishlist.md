# Wishlist

Requested topics for the weekly digest, one per line as `- <topic>`. The next run takes the first item and removes it.
Each item suggests a domain and format; the run may change the format if the research points elsewhere.
Items are ordered so that consecutive weeks rotate across domains.

- DPO from first principles: deriving it from the RLHF objective, and where it diverges from PPO in practice (domain: Training and post-training; format: paper)
- Self-consistency and best-of-n: how much accuracy each extra sample buys, and where the curve flattens (domain: Reasoning and test-time compute; format: deep-dive)
- What actually limits LLM training throughput: data, tensor, pipeline and expert parallelism and their communication costs (domain: AI infrastructure; format: deep-dive)
- How vision-language models turn an image into tokens: patching, resolution tiling, and the token-count cost (domain: Multimodal; format: deep-dive)
- Sparse autoencoders for interpretability: what a feature is, how dictionary learning finds features, and the known limits (domain: Alignment and interpretability; format: paper)
- How a production coding agent is built, from its published engineering material: loop, tools, context and evaluation (domain: Production case studies; format: case-study)
- Hybrid search: BM25 plus dense retrieval, and how reciprocal rank fusion and score normalisation merge them (domain: Retrieval and knowledge; format: build)
- PagedAttention and KV cache memory: fragmentation, block tables, prefix sharing and eviction (domain: Inference and serving; format: deep-dive)
- Sandboxing agents that run code: containers vs gVisor vs microVMs, and which escape paths each one blocks (domain: Security and guardrails; format: landscape)
- Mixture-of-experts routing: top-k gating, load-balancing losses, expert capacity and dropped tokens (domain: Model architecture; format: deep-dive)
- Benchmark contamination: how it happens, how it is detected, and how much it inflates scores (domain: Evaluation and benchmarks; format: benchmark)
- RL with verifiable rewards: how GRPO-style training works for math and code, and what reward hacking looks like there (domain: Training and post-training; format: deep-dive)
- Process reward models vs outcome reward models for verifying reasoning steps (domain: Reasoning and test-time compute; format: paper)
- GPU memory math for serving: weights, KV cache and activations, worked through for one model at several batch sizes (domain: AI infrastructure; format: build)
- How speech models stream: chunked encoders, latency budgets, and the end-of-turn detection problem (domain: Multimodal; format: deep-dive)
- Reward hacking and specification gaming in RL-trained models: documented cases and the detection methods (domain: Alignment and interpretability; format: landscape)
- How a company scaled a RAG system in production, from its published write-ups: what broke and what fixed it (domain: Production case studies; format: case-study)
- Rerankers: cross-encoders vs late interaction (ColBERT), and the latency and recall trade-off of each (domain: Retrieval and knowledge; format: deep-dive)
- Prefill/decode disaggregation: why the two phases want different hardware, and the cost of moving the KV cache between them (domain: Inference and serving; format: deep-dive)
- Supply-chain risk in models and agent tools: pickle loading, poisoned weights, malicious MCP servers and skills (domain: Security and guardrails; format: deep-dive)
- State-space and hybrid models: how Mamba-style selective scans work, and why hybrids keep some attention layers (domain: Model architecture; format: paper)
- Building an eval suite for an agent: task design, graders, variance across runs, and how many samples you need (domain: Evaluation and benchmarks; format: build)
- Knowledge distillation for LLMs: logit vs sequence-level distillation, and what the student actually inherits (domain: Training and post-training; format: deep-dive)
- When test-time compute beats a bigger model: the compute-optimal inference results and their caveats (domain: Reasoning and test-time compute; format: paper)
- LLM observability: what to trace in an agent run, sampling strategies, and cost attribution per request (domain: AI infrastructure; format: deep-dive)
- Document understanding: OCR pipelines vs end-to-end VLMs for PDFs, tables and forms (domain: Multimodal; format: landscape)
- Chain-of-thought faithfulness: does the written reasoning reflect what the model computed? Methods and evidence (domain: Alignment and interpretability; format: paper)
- An agent system that failed in production, from public post-mortems: what went wrong and what would have caught it (domain: Production case studies; format: case-study)
