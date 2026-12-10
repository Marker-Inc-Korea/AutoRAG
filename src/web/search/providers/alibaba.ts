import { ALIBABA_BASE_URL_ENV, ALIBABA_DEFAULT_BASE_URL } from "../../../providers/alibaba.ts";
import { resolveModelNativeCredential } from "../model-auth.ts";
import type { SearchResponse } from "../types.ts";
import type { SearchAvailabilityContext, SearchParams } from "./base.ts";
import { SearchProvider } from "./base.ts";
import { searchResponsesApi } from "./responses-api.ts";

export class AlibabaProvider extends SearchProvider {
	readonly id = "alibaba" as const;
	readonly label = "Alibaba";

	isAvailable(context?: SearchAvailabilityContext): boolean {
		return resolveModelNativeCredential("alibaba", context?.modelAuth) !== undefined;
	}

	search(params: SearchParams): Promise<SearchResponse> {
		return searchResponsesApi(
			{
				providerId: "alibaba",
				defaultBaseUrl: ALIBABA_DEFAULT_BASE_URL,
				defaultModel: "qwen4-max",
				modelEnvVar: "ALIBABA_SEARCH_MODEL",
				baseUrlEnvVar: ALIBABA_BASE_URL_ENV,
				missingCredentialMessage:
					"Alibaba credentials not found. Configure an Alibaba model for the agent or set ALIBABA_API_KEY (or DASHSCOPE_API_KEY).",
			},
			params,
		);
	}
}
