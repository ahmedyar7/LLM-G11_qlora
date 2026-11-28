| model | accuracy | accuracy_95ci | macro_f1 | macro_f1_95ci | human_overall_1to5 | gpu_mem_loaded_gb | peak_train_mem_gb | train_time_min | adapter_mb | MB_per_comm_round |
|---|---|---|---|---|---|---|---|---|---|---|
| Original (fp16) | 0.555 | 0.505-0.605 | 0.2429 | 0.226-0.261 | 3.82 | 2.875 | - | - | - | - |
| Original (NF4) | 0.5625 | 0.515-0.613 | 0.2686 | 0.239-0.305 | not rated | 1.074 | - | - | - | - |
| LoRA (16-bit) | 0.73 | 0.685-0.772 | 0.5094 | 0.480-0.537 | 3.95 | 2.944 | 7.545 | 11.49 | 70.49 | 704.9 |
| QLoRA (4-bit) | 0.7025 | 0.655-0.745 | 0.4892 | 0.458-0.517 | 3.96 | 1.143 | 6.722 | 14.82 | 70.49 | 704.9 |

Majority class (always 'yes'): accuracy 0.5525. Test set: 400 PubMedQA questions; GPU: Tesla T4. Full-model transfer per round would be 29,444.4 MB (5 clients, download + upload).