# HTTP operation coverage in MCP

| OpenAPI operationId | MCP tool or exclusion |
| --- | --- |
| `getOpenApi` | Excluded: HTTP contract discovery; MCP uses `tools/list`. |
| `getInterpBenchmark` | `interp_benchmark` |
| `getState` | `get_state` |
| `getStateCapabilities` | `get_state` |
| `listEvaluationSets` | `list_evaluation_sets` |
| `registerEvaluationSet` | Excluded: Operator registers reviewed evaluation sets. |
| `listFindings` | `list_findings` |
| `createFinding` | `create_finding` |
| `getFinding` | `get_finding` |
| `addFindingEvidence` | `add_evidence` |
| `replayFinding` | `replay_finding` |
| `streamEvents` | Excluded: SSE transport; poll with `get_state`, `get_job`, or `get_conversion`. |
| `suggestPaths` | `suggest_paths` |
| `registerWeightCalibration` | `register_weight_calibration` |
| `getMcpStream` | Excluded: MCP transport, not a tool. |
| `sendMcpMessage` | Excluded: MCP transport, not a tool. |
| `listModels` | `list_models` |
| `createModel` | `register_model` |
| `deleteModel` | `forget_model` |
| `readLineage` | `lineage` |
| `queueWeightSpectra` | `weight_spectra` |
| `diffTensors` | `diff_tensors` |
| `diffTraces` | `diff_traces` |
| `diffBehavior` | `diff_behavior` |
| `diffTokenLoss` | `read_token_loss_diff` |
| `listScratch` | `list_scratch` |
| `createScratch` | `create_scratch` |
| `mergeModels` | `merge_models` |
| `runHeretic` | `run_heretic` |
| `reproduceHeretic` | `reproduce_heretic` |
| `compileProgram` | `compile_program` |
| `runProgram` | `run_program` |
| `getScratch` | `get_scratch` |
| `editScratch` | `apply_edit` |
| `ablateScratchDirection` | `ablate_direction` |
| `rotateScratchNeurons` | `rotate_neurons` |
| `listRotationLists` | `list_rotation_lists` |
| `getRotationList` | `get_rotation_list` |
| `importRotationList` | Excluded: A list file can exceed the MCP request limit. |
| `deleteRotationList` | Excluded: The operator manages the stored lists. |
| `searchAblation` | `search_ablation` |
| `pruneScratch` | `prune_model` |
| `planScratchExperts` | `plan_experts` |
| `pruneScratchExperts` | `prune_experts` |
| `getScratchDelta` | `get_scratch_delta` |
| `revertIndexedScratch` | `revert_indexed_scratch` |
| `romeEdit` | `rome_edit` |
| `memitEdit` | `memit_edit` |
| `alphaEdit` | `alphaedit_edit` |
| `convertScratchGguf` | `convert_scratch_gguf` |
| `exportScratchLora` | `export_scratch_lora` |
| `listScratchLoras` | `list_scratch_loras` |
| `exportRotationListLora` | `export_rotation_lora` |
| `listLoraExports` | `list_lora_exports` |
| `getLoraExport` | `get_lora_export` |
| `registerLoraExport` | Excluded: Operator registers exported LoRA adapters in the Library. |
| `judgeScratchAnswers` | `judge_answers` |
| `scoreScratchNeurons` | `score_neurons` |
| `listAnswerRuns` | `get_answer_runs` |
| `searchScratchRotations` | `search_rotations` |
| `listRotationSearches` | `list_rotation_searches` |
| `getRotationSearch` | `get_rotation_search` |
| `continueRotationSearch` | `continue_rotation_search` |
| `stopRotationSearch` | `stop_rotation_search` |
| `cancelRotationSearch` | `cancel_rotation_search` |
| `testRotationSearchResult` | `test_rotation_search_result` |
| `approveHostedJudge` | Excluded: Only the operator approves that data leaves the machine. |
| `cancelAnswerRun` | Excluded: Cancel the generation job with `cancel_job`; the web app cancels a hosted run. |
| `nextAnswerLabel` | Excluded: Returns private answer text for blind hand labels. |
| `labelAnswer` | Excluded: Hand labels are the operator's. |
| `undoAnswerLabel` | Excluded: Hand labels are the operator's. |
| `listJudgeCalibrations` | Excluded: `get_answer_runs` shows what a judge is calibrated for. |
| `calibrateJudge` | Excluded: The operator calibrates after labelling. |
| `getScratchChecks` | `get_checks` |
| `runScratchChecks` | `run_checks` |
| `discardScratch` | `discard_scratch` |
| `requestScratchPublish` | `request_publish` |
| `approveScratch` | Excluded: Operator approves publication. |
| `discardScratchFiles` | Excluded: Operator removes files of published lineage. |
| `createPrompt` | `create_prompt` |
| `updatePrompt` | `update_prompt` |
| `deletePrompt` | `delete_prompt` |
| `createJob` | `start_trace`, `compute_direction`, `steer_feature`, `tensor_sensitivity`, `find_circuit`, `quantization_damage_map`, `create_job` |
| `getJob` | `get_job` |
| `listDirections` | `list_directions` |
| `importDirection` | Excluded: Operator verifies and imports external directions. |
| `appendDirectionAnnotation` | Excluded: Operator records append-only direction notes. Use `get_direction` to read notes. |
| `exportDirection` | `export_direction` |
| `getDirection` | `get_direction` |
| `getTraceManifest` | `read_trace` |
| `getTensorSensitivity` | `read_tensor_sensitivity` |
| `getCircuit` | `read_circuit` |
| `getQuantizationDamage` | `read_quantization_damage` |
| `getTraceTensor` | `read_trace` |
| `readFeatureTrace` | `read_feature_trace` |
| `getTraceLogitLens` | `read_trace` |
| `getTraceModelLogits` | `read_trace` |
| `getRoutingAtlas` | `routing_atlas` |
| `listInterventions` | `list_interventions` |
| `createIntervention` | `create_intervention`, `create_direction_intervention` |
| `createInterventionVersion` | `new_intervention_version` |
| `getInterventionVersion` | `get_intervention` |
| `exportInterventionGguf` | `export_control_vector` |
| `listSaes` | `list_saes` |
| `createSae` | `create_sae` |
| `createSaeVersion` | `create_sae_version` |
| `getSaeVersion` | `get_sae_version` |
| `removeSaeWeights` | Excluded: The operator removes stored weights. |
| `exportSaeWeights` | `export_sae_weights` |
| `importCrosscoder` | `import_crosscoder` |
| `getCrosscoderDiff` | `crosscoder_diff` |
| `removeCrosscoder` | Excluded: The operator removes stored weights. |
| `exportCrosscoderWeights` | `export_crosscoder_weights` |
| `cancelJob` | `cancel_job` |
| `getSettings` | Excluded: Operator worker settings. |
| `putSettings` | Excluded: Operator worker settings. |
| `getAgentProvider` | Excluded: Operator provider settings. |
| `putAgentProvider` | Excluded: Operator provider settings. |
| `setAgentProviderKey` | Excluded: Provider credential management. |
| `removeAgentProviderKey` | Excluded: Provider credential management. |
| `listAgentSessions` | Excluded: Workbench agent session management. |
| `startAgentSession` | Excluded: Workbench agent session management. |
| `getAgentSession` | Excluded: Workbench agent session management. |
| `cancelAgentSession` | Excluded: Workbench agent session management. |
| `getHfTokenStatus` | Excluded: Hugging Face credential management. |
| `getHfTokenVaultStatus` | Excluded: Hugging Face credential management. |
| `setHfTokenVault` | Excluded: Hugging Face credential management. |
| `deleteHfTokenVault` | Excluded: Hugging Face credential management. |
| `publishHf` | Excluded: Only the operator can upload artifacts to Hugging Face. |
| `setHfToken` | Excluded: Hugging Face credential management. |
| `removeHfToken` | Excluded: Hugging Face credential management. |
| `planModelDirectory` | Excluded: Operator reviews directory grants. |
| `confirmModelDirectory` | Excluded: Operator confirms directory grants. |
| `getAdminState` | Excluded: Infrastructure administration. |
| `applyAdminAction` | Excluded: Infrastructure administration. |
| `prepareWeights` | Excluded: No MCP tools for weight preparation. |
| `listSshIdentities` | Excluded: SSH credential management. |
| `probeSshHostKey` | Excluded: Operator verifies SSH host keys. |
| `listSshHosts` | Excluded: SSH host administration. |
| `createSshHost` | Excluded: SSH host administration. |
| `updateSshHost` | Excluded: SSH host administration. |
| `removeSshHost` | Excluded: SSH host administration. |
| `provisionSshHost` | Excluded: Operator provisions SSH hosts. |
| `getProfileCatalog` | `get_profile_catalog` |
| `getGgufCatalog` | `get_gguf_catalog` |
| `getProfileExportOptions` | `get_profile_export_options` |
| `listProfiles` | `list_profiles` |
| `saveProfile` | `save_profile` |
| `checkConversionEligibility` | `check_conversion_eligibility` |
| `createConversion` | `create_conversion` |
| `listConversions` | Excluded: bounded list for the workbench; `list_conversions` reads the whole history. |
| `listConversionHistory` | `list_conversions` |
| `listJobs` | `list_jobs` |
| `getConversion` | `get_conversion` |
| `cancelConversion` | `cancel_conversion` |
| `listFlows` | `list_flows` |
| `createFlow` | `create_flow` |
| `getFlow` | `get_flow` |
| `approveFlowStep` | Excluded: Only the operator approves flow approval gates. |
| `cancelFlow` | `cancel_flow` |
| `getReleaseActivation` | `get_release_activation` |
| `runContrastiveLora` | `contrastive_lora` |
| `listLiveContainers` | Excluded: Operator inspects host Docker containers. |
| `createLiveSession` | Excluded: Operator attaches or launches live GPU sessions. |
| `listLiveSessions` | Excluded: Operator lists live sessions; MCP uses `live_status` for an active session ID. |
| `getLiveSession` | `live_status` |
| `deleteLiveSession` | Excluded: Operator closes or removes live GPU sessions. |
| `listLiveTensors` | `live_tensors` |
| `readLiveTensor` | `live_read` |
| `editLiveTensor` | `live_edit` |
| `undoLiveEdit` | `live_undo` |
| `restoreLiveWeights` | `live_restore` |
| `checkLiveRestore` | `live_check_restore` |
| `askLiveModel` | `live_ask` |
| `validateLiveCandidate` | `live_validate` |
| `exportLiveCheckpoint` | Excluded: Operator exports checkpoints to disk with optional bearer auth. |
| `exportLiveLora` | Excluded: Operator exports LoRA adapters from live sessions with optional bearer auth. |
| `startLiveSelfEdit` | Excluded: Operator starts autonomous self-edit runs. |
| `getLiveSelfEditRun` | Excluded: Operator polls autonomous self-edit runs. |
| `cancelLiveSelfEditRun` | Excluded: Operator cancels autonomous self-edit runs. |
