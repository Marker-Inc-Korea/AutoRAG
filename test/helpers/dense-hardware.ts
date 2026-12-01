import { vi } from "vitest";
import { AUTORAG_HARDWARE_OVERRIDE_ENV } from "../../src/minsync/hardware.ts";

/** Select the full retrieval tier for tests that exercise automatic dense-model selection. */
export function useDenseHardware(): () => void {
	vi.stubEnv(
		AUTORAG_HARDWARE_OVERRIDE_ENV,
		JSON.stringify({ platform: "darwin", arch: "arm64", cores: 8, totalRamBytes: 32 * 1024 ** 3, cudaGpus: [] }),
	);
	return () => vi.unstubAllEnvs();
}
