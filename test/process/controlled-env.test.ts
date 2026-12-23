import { describe, expect, it } from "vitest";
import {
	buildControlledEnv,
	deleteEnvEntry,
	getEnvEntry,
	SAFE_INHERITED_ENV_KEYS,
	setEnvEntry,
} from "../../src/process/controlled-env.ts";
import { resolveTaskkillCommand } from "../../src/process/terminate-tree.ts";

describe("buildControlledEnv", () => {
	it("inherits Windows runtime keys case-insensitively on win32 and strips secrets", () => {
		const env = buildControlledEnv({
			platform: "win32",
			baseEnv: {
				Path: "C:\\Windows\\System32",
				userprofile: "C:\\Users\\Alice",
				HOMEDRIVE: "C:",
				HOMEPATH: "\\Users\\Alice",
				appdata: "C:\\Users\\Alice\\AppData\\Roaming",
				localappdata: "C:\\Users\\Alice\\AppData\\Local",
				systemroot: "C:\\Windows",
				SystemDrive: "C:",
				windir: "C:\\Windows",
				pathext: ".COM;.EXE;.BAT;.CMD",
				comspec: "C:\\Windows\\System32\\cmd.exe",
				INL_CACHE_DIR: "C:\\cache\\inl",
				OPENAI_API_KEY: "sk-secret",
				AWS_SECRET_ACCESS_KEY: "aws-secret",
			},
		});

		expect(env).toEqual({
			Path: "C:\\Windows\\System32",
			userprofile: "C:\\Users\\Alice",
			HOMEDRIVE: "C:",
			HOMEPATH: "\\Users\\Alice",
			appdata: "C:\\Users\\Alice\\AppData\\Roaming",
			localappdata: "C:\\Users\\Alice\\AppData\\Local",
			systemroot: "C:\\Windows",
			SystemDrive: "C:",
			windir: "C:\\Windows",
			pathext: ".COM;.EXE;.BAT;.CMD",
			comspec: "C:\\Windows\\System32\\cmd.exe",
			INL_CACHE_DIR: "C:\\cache\\inl",
		});
		expect(SAFE_INHERITED_ENV_KEYS).toContain("USERPROFILE");
		expect(SAFE_INHERITED_ENV_KEYS).toContain("XDG_STATE_HOME");
	});

	it("deduplicates case-variant overrides and deletions on win32", () => {
		const overridden = buildControlledEnv({
			platform: "win32",
			baseEnv: {
				Path: "C:\\Windows\\System32",
				Temp: "C:\\Temp",
			},
			configuredEnv: {
				PATH: "C:\\Custom\\Bin",
				TEMP: undefined,
			},
		});

		expect(overridden).toEqual({ PATH: "C:\\Custom\\Bin" });
		expect(Object.keys(overridden)).toEqual(["PATH"]);
	});

	it("matches allowed prefixes and extra keys case-insensitively on win32 and case-sensitively on posix", () => {
		const baseEnv = {
			discrawl_db_path: "C:\\discrawl.db",
			custom_embed_key: "embed-secret",
			UNRELATED_KEY: "nope",
		};

		const winEnv = buildControlledEnv({
			platform: "win32",
			baseEnv,
			allowedPrefixes: ["DISCRAWL_"],
			extraAllowedKeys: ["CUSTOM_EMBED_KEY"],
		});
		expect(winEnv).toEqual({
			discrawl_db_path: "C:\\discrawl.db",
			custom_embed_key: "embed-secret",
		});

		const posixEnv = buildControlledEnv({
			platform: "linux",
			baseEnv,
			allowedPrefixes: ["DISCRAWL_"],
			extraAllowedKeys: ["CUSTOM_EMBED_KEY"],
		});
		expect(posixEnv).toEqual({});
	});

	it("supports case-insensitive get, set, and delete helpers on win32", () => {
		const env: NodeJS.ProcessEnv = { Path: "C:\\Windows", LocalAppData: "C:\\Local" };
		expect(getEnvEntry(env, "PATH", "win32")).toBe("C:\\Windows");
		expect(getEnvEntry(env, "PATH", "linux")).toBeUndefined();

		setEnvEntry(env, "PATH", "C:\\Bin", "win32");
		expect(env).toEqual({ PATH: "C:\\Bin", LocalAppData: "C:\\Local" });

		deleteEnvEntry(env, "LOCALAPPDATA", "win32");
		expect(env).toEqual({ PATH: "C:\\Bin" });
	});
});

describe("resolveTaskkillCommand", () => {
	it("resolves taskkill.exe under SystemRoot case-insensitively and falls back to taskkill", () => {
		expect(resolveTaskkillCommand({ systemroot: "C:\\Windows" })).toBe("C:\\Windows\\System32\\taskkill.exe");
		expect(resolveTaskkillCommand({ SystemRoot: "D:\\Win" })).toBe("D:\\Win\\System32\\taskkill.exe");
		expect(resolveTaskkillCommand({})).toBe("taskkill");
	});
});
