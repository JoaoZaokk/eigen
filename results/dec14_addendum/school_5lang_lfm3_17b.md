# 5-Language Progressive Textbook School + 80-Agent Swarm + Full-BF16 Graduation — `/home/joaoz/ai/models/LFM3-1.7B` (`[MEDIDO]`)

- **Updated (UTC):** `2026-12-14T12:51:20.370370+00:00` | **GPU:** `NVIDIA GeForce RTX 3090` | **Unfrozen Full-BF16:** `1728.8M` params
- **Total Swarm Compiled Rollouts:** `608` | **Peak Aggregate Swarm Throughput:** `767.3 tok/s`

## 1. Blind 15-Task Graduation Exam Curve (Closed-Book, Exoskeleton OFF unless noted)

| Stage | **TOTAL (`15`)** | Python (`3`) | C (`3`) | C++20 (`3`) | C# (`3`) | Rust (`3`) | Mean Think | Nat Close | Agg tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0_Base_SOLO_ExoskeletonOFF` | **0/15** (`0.0%`) | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | `1024.1` | `0%` | `907.3` |
| `0b_Base_WithCassandraGuard` | **2/15** (`13.3%`) | 0/3 | 0/3 | 1/3 | 0/3 | 1/3 | `696.1` | `100%` | `855.8` |
| `1_AfterGrade1_SOLO_EXO_OFF` | **1/15** (`6.7%`) | 0/3 | 0/3 | 1/3 | 0/3 | 0/3 | `1023.8` | `0%` | `1019.3` |
| `2_AfterGrade2_SOLO_EXO_OFF` | **1/15** (`6.7%`) | 1/3 | 0/3 | 0/3 | 0/3 | 0/3 | `1018.1` | `13%` | `946.5` |
| `3_AfterGrade3_SOLO_EXO_OFF` | **1/15** (`6.7%`) | 0/3 | 1/3 | 0/3 | 0/3 | 0/3 | `998.8` | `20%` | `984.9` |
| `4_AfterGrade4_SOLO_EXO_OFF` | **0/15** (`0.0%`) | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | `815.9` | `33%` | `757.5` |
| `5_Graduated_80Agent_Swarm_OnBlindExam` | **9/15** (`60.0%`) | 3/3 | 2/3 | 2/3 | 1/3 | 1/3 | `-` | `0%` | `708.6` |

## 2. Per-Grade 80-Agent Textbook Class & Mastery Gate Audit

| Grade | Swarm Self-Solved (`10`) | Teacher Seeds Used | Swarm Rollouts | Agg tok/s | Full-BF16 Loss | Closed-Book Mastery (`EXO OFF`) |
|---|---:|---:|---:|---:|---:|---:|
| Grade 1 | **8/10** | `2` | `112` | `651.3` | `1.2339` | **1/10** (`10%`) |
| Grade 2 | **6/10** | `4` | `160` | `736.0` | `0.789` | **2/10** (`20%`) |
| Grade 3 | **1/10** | `9` | `224` | `654.0` | `0.5853` | **1/10** (`10%`) |
| Grade 4 | **9/10** | `1` | `112` | `579.9` | `0.4211` | **0/10** (`0%`) |
