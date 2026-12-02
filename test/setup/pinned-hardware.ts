/**
 * `minSync.embedder` and `minSync.sparse` default to "auto", which picks the dense / sparse / BM25
 * tier from the host's RAM, cores and GPU. Left alone, a test's outcome depends on the machine it
 * runs on: a 32 GiB laptop lands on the full tier, a small CI runner on "sparse". Pin one roomy
 * Apple Silicon profile so every test sees the same host. Tests of the tiering itself set their own
 * `AUTORAG_HARDWARE_OVERRIDE` (or pass a hardware profile) and restore this value afterwards.
 */
process.env.AUTORAG_HARDWARE_OVERRIDE = JSON.stringify({
	platform: "darwin",
	arch: "arm64",
	cores: 10,
	totalRamBytes: 32 * 1024 ** 3,
	cudaGpus: [],
});
// MinSync's own override takes second place in the probe; keep a developer's from leaking in.
delete process.env.MINSYNC_HARDWARE_OVERRIDE;
