import { describe, expect, it } from "vitest";
import {
	isSupportedWombatVersion,
	parseWombatVersion,
	WOMBAT_MIN_VERSION,
} from "../../../src/datasource/skills/wombat/version.ts";

describe("wombat version floor", () => {
	it("requires at least 0.1.7 for built-in conversation memory and Dazzi sessions", () => {
		expect(WOMBAT_MIN_VERSION).toBe("0.1.7");
		expect(parseWombatVersion("wombat 0.1.7\n")).toBe("0.1.7");
		expect(parseWombatVersion("wombat 0.1.7-rc.1")).toBe("0.1.7");
		expect(parseWombatVersion("invalid output")).toBeUndefined();
		expect(isSupportedWombatVersion("0.1.6")).toBe(false);
		expect(isSupportedWombatVersion("0.1.7")).toBe(true);
		expect(isSupportedWombatVersion("0.2.0")).toBe(true);
	});
});
