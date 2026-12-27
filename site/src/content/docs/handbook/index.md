---
title: Handbook
description: Complete operator guide for Backpropagate v1.10.0 — install, Web UI, training, VRAM sizing, export, security, and CLI reference.
sidebar:
  order: 0
---

Welcome to the Backpropagate handbook. This is the complete operator guide — every flag, every environment variable, every error code, and every recipe — from first install through training, export, and running your fine-tune locally with Ollama.

<div class="bp-cta-row">
  <a class="bp-cta-primary" href="/backpropagate/handbook/getting-started/">Getting Started →</a>
  <a class="bp-cta-secondary" href="/backpropagate/handbook/web-ui/">Web UI Tour</a>
  <a class="bp-cta-secondary" href="/backpropagate/handbook/troubleshooting/">Troubleshooting</a>
  <a class="bp-cta-link" href="/backpropagate/">← Backpropagate Home</a>
</div>

## What's inside

<div class="bp-dir-grid">
  <div class="bp-dir-card">
    <div class="bp-dir-head">
      <h3>Start &amp; Web UI</h3>
      <span class="bp-dir-pill">4 chapters</span>
    </div>
    <ul class="bp-dir-list">
      <li><a href="/backpropagate/handbook/getting-started/">Getting Started</a> — Install and train your first model in under 5 minutes</li>
      <li><a href="/backpropagate/handbook/beginners/">Beginners Guide</a> — Step-by-step walkthrough for first-time fine-tuners</li>
      <li><a href="/backpropagate/handbook/web-ui/">Web UI tour</a> — Browser interface page by page with live screenshots</li>
      <li><a href="/backpropagate/handbook/recipes/">Recipes</a> — Paste-and-run operator snippets keyed by task</li>
    </ul>
  </div>

  <div class="bp-dir-card">
    <div class="bp-dir-head">
      <h3>Training &amp; Export</h3>
      <span class="bp-dir-pill">4 chapters</span>
    </div>
    <ul class="bp-dir-list">
      <li><a href="/backpropagate/handbook/training/">Training</a> — Basic training, multi-run SLAO, callbacks, datasets, and presets</li>
      <li><a href="/backpropagate/handbook/preference-tuning/">Preference tuning (ORPO / SimPO / KTO)</a> — Paired vs. unpaired data, VRAM envelope, and cited papers</li>
      <li><a href="/backpropagate/handbook/full-fine-tuning/">Full fine-tuning (<code>mode="full"</code>)</a> — Full FT ceilings, offload on Linux/WSL2, and LoRA-vs-full tradeoffs</li>
      <li><a href="/backpropagate/handbook/export/">Export</a> — GGUF export, Ollama registration, quantization, and custom Modelfiles</li>
    </ul>
  </div>

  <div class="bp-dir-card">
    <div class="bp-dir-head">
      <h3>Hardware, Security &amp; Recovery</h3>
      <span class="bp-dir-pill">6 chapters</span>
    </div>
    <ul class="bp-dir-list">
      <li><a href="/backpropagate/handbook/estimate-vram/">VRAM estimator</a> — <code>Trainer.estimate_vram()</code> and <code>backprop estimate-vram</code> pre-flight checks</li>
      <li><a href="/backpropagate/handbook/troubleshooting/">Troubleshooting</a> — Symptoms-first reverse index for first-run failures</li>
      <li><a href="/backpropagate/handbook/troubleshooting-cuda/">Troubleshooting (CUDA)</a> — OOM, CUBLAS, NCCL, mixed-precision, and driver mismatches</li>
      <li><a href="/backpropagate/handbook/error-codes/">Error codes</a> — Structured <code>BackpropagateError.code</code> catalog with fixes</li>
      <li><a href="/backpropagate/handbook/security/">Security</a> — Threat model, auth middleware (GHSA-f65r-h4g3-3h9h), and safe deployment</li>
      <li><a href="/backpropagate/handbook/privacy/">Privacy</a> — Local-first data posture, telemetry zero-collection, and redaction</li>
    </ul>
  </div>

  <div class="bp-dir-card">
    <div class="bp-dir-head">
      <h3>Reference &amp; Upgrades</h3>
      <span class="bp-dir-pill">4 chapters</span>
    </div>
    <ul class="bp-dir-list">
      <li><a href="/backpropagate/handbook/cli-reference/">CLI reference</a> — Every <code>backprop</code> subcommand and flag</li>
      <li><a href="/backpropagate/handbook/env-vars/">Environment variables</a> — Every <code>BACKPROPAGATE_*</code> knob grouped by family</li>
      <li><a href="/backpropagate/handbook/reference/">Reference</a> — Architecture, GPU safety, checkpoints, Windows support, and bug reports</li>
      <li><a href="/backpropagate/handbook/migrations/">Migrations</a> — Operator upgrade paths across Backpropagate versions</li>
    </ul>
  </div>
</div>
