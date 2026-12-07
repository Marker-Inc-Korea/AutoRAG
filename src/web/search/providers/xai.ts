// Ported from oh-my-pi (can1357/oh-my-pi, MIT).
import { resolveModelNativeCredential } from "../model-auth.ts";
import type { SearchResponse } from "../types.ts";
import type { SearchAvailabilityContext, SearchParams } from "./base.ts";
import { SearchProvider } from "./base.ts";
import { searchResponsesApi } from "./responses-api.ts";

export class XaiProvider extends SearchProvider {
	readonly id = "xai" as const;
	readonly label = "xAI";

	isAvailable(context?: SearchAvailabilityContext): boolean {
		return resolveModelNativeCredential("xai", context?.modelAuth) !== undefined;
	}

	search(params: SearchParams): Promise<SearchResponse> {
		return searchResponsesApi(
			{
				providerId: "xai",
				defaultBaseUrl: "https://api.x.ai/v1",
				defaultModel: "grok-4.5",
				modelEnvVar: "XAI_SEARCH_MODEL",
				missingCredentialMessage:
					"xAI credentials not found. Configure an xAI model for the agent or set XAI_API_KEY.",
			},
			params,
		);
	}
}
