import { describe, expect, it } from "vitest";
import {
	buildOfficePersonaPrompt,
	DEFAULT_OFFICE_PERSONA_ID,
	getOfficePersona,
	listOfficePersonas,
	OFFICE_PERSONA_IDS,
} from "../../src/agent/persona.ts";
import { buildSystemPrompt } from "../../src/agent/system-prompt.ts";
import { getAutomationProfile } from "../../src/profiles/automation-profiles.ts";

describe("office persona registry and prompt routing", () => {
	it("registers all expected office personas with structured definitions", () => {
		expect(OFFICE_PERSONA_IDS).toEqual(["office-librarian", "automation-assistant", "document-editor"]);
		expect(DEFAULT_OFFICE_PERSONA_ID).toBe("office-librarian");

		const listed = listOfficePersonas();
		expect(listed.map((item) => item.id)).toEqual([...OFFICE_PERSONA_IDS]);

		for (const id of OFFICE_PERSONA_IDS) {
			const definition = getOfficePersona(id);
			expect(definition.id).toBe(id);
			expect(definition.role.trim().length).toBeGreaterThan(0);
			expect(definition.audience.trim().length).toBeGreaterThan(0);
			expect(definition.voice.trim().length).toBeGreaterThan(0);
			expect(definition.communicationRules.length).toBeGreaterThan(0);
			expect(buildOfficePersonaPrompt(id).trim().length).toBeGreaterThan(0);
		}
	});

	it("routes buildSystemPrompt persona selection with office-librarian default", () => {
		const defaultPrompt = buildSystemPrompt({ toolNames: ["search_all_documents"] });
		const explicitDefault = buildSystemPrompt({
			toolNames: ["search_all_documents"],
			persona: "office-librarian",
		});
		const editorPrompt = buildSystemPrompt({
			toolNames: ["search_all_documents"],
			persona: "document-editor",
		});

		expect(defaultPrompt).toBe(explicitDefault);
		expect(editorPrompt).not.toBe(defaultPrompt);
	});

	it("attaches automation-assistant persona metadata to automation profiles", () => {
		for (const profileId of ["file-triage", "file-organizer"] as const) {
			const def = getAutomationProfile(profileId);
			expect(def).toBeDefined();
			const built = def!.build({ task: "Organize incoming receipts" });
			expect(built.persona).toBe("automation-assistant");
		}
	});
});
