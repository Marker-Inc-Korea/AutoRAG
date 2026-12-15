export interface SanitizedBookmarkUrl {
	readonly url: string;
	readonly host: string;
}

const SENSITIVE_PARAM_EXACT = new Set<string>([
	"token",
	"access_token",
	"refresh_token",
	"id_token",
	"auth_token",
	"csrf_token",
	"xsrf_token",
	"oauth_token",
	"security_token",
	"session_token",
	"bearer_token",
	"api_token",
	"reset_token",
	"verify_token",
	"invite_token",
	"jwt",
	"bearer",
	"api_key",
	"apikey",
	"key",
	"access_key",
	"secret_key",
	"private_key",
	"client_key",
	"app_key",
	"auth_key",
	"signing_key",
	"subscription_key",
	"awsaccesskeyid",
	"x_api_key",
	"x_auth_token",
	"x_access_token",
	"secret",
	"client_secret",
	"app_secret",
	"api_secret",
	"shared_secret",
	"webhook_secret",
	"password",
	"passwd",
	"pwd",
	"passcode",
	"auth",
	"authorization",
	"oauth",
	"credential",
	"credentials",
	"x_amz_credential",
	"x_goog_credential",
	"code",
	"auth_code",
	"authorization_code",
	"access_code",
	"verification_code",
	"otp",
	"totp",
	"session",
	"session_id",
	"sessionid",
	"sessid",
	"sid",
	"phpsessid",
	"jsessionid",
	"sig",
	"signature",
	"x_amz_signature",
	"x_goog_signature",
	"x_amz_security_token",
	"hmac",
]);

const SENSITIVE_PARAM_COMPACT = new Set<string>([...SENSITIVE_PARAM_EXACT].map((entry) => entry.replace(/_/gu, "")));

const SENSITIVE_PARAM_TOKENS = new Set<string>([
	"token",
	"secret",
	"password",
	"passwd",
	"pwd",
	"apikey",
	"signature",
	"credential",
	"credentials",
	"sessionid",
	"sessid",
	"passcode",
	"jwt",
	"bearer",
]);

const SENSITIVE_PARAM_SUFFIXES = [
	"_key",
	"_token",
	"_secret",
	"_auth",
	"_sig",
	"_signature",
	"_session",
	"_sid",
	"_password",
	"_passwd",
	"_pwd",
	"_credential",
];

function decodeParamName(raw: string): string {
	let current = raw;
	for (let pass = 0; pass < 2; pass += 1) {
		if (!current.includes("%")) break;
		try {
			const decoded = decodeURIComponent(current);
			if (decoded === current) break;
			current = decoded;
		} catch {
			break;
		}
	}
	return current.trim().toLowerCase();
}

export function isSensitiveBookmarkQueryParam(rawName: string): boolean {
	const decoded = decodeParamName(rawName);
	if (decoded.length === 0) return false;
	const canonical = decoded.replace(/[^a-z0-9]+/gu, "_").replace(/^_+|_+$/gu, "");
	const compact = decoded.replace(/[^a-z0-9]+/gu, "");
	if (canonical.length === 0 && compact.length === 0) return false;
	if (SENSITIVE_PARAM_EXACT.has(canonical) || SENSITIVE_PARAM_COMPACT.has(compact)) {
		return true;
	}
	const tokens = canonical.split("_").filter((token) => token.length > 0);
	if (tokens.some((token) => SENSITIVE_PARAM_TOKENS.has(token))) {
		return true;
	}
	return SENSITIVE_PARAM_SUFFIXES.some((suffix) => canonical.endsWith(suffix));
}

export function sanitizeBookmarkUrl(rawUrl: string): SanitizedBookmarkUrl | undefined {
	const trimmed = rawUrl.trim();
	if (trimmed.length === 0) return undefined;
	let parsed: URL;
	try {
		parsed = new URL(trimmed);
	} catch {
		return undefined;
	}
	if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
		return undefined;
	}
	const host = parsed.hostname.trim();
	if (host.length === 0) return undefined;

	parsed.username = "";
	parsed.password = "";
	parsed.hash = "";

	const kept: Array<readonly [string, string]> = [];
	for (const [key, value] of parsed.searchParams.entries()) {
		if (!isSensitiveBookmarkQueryParam(key)) {
			kept.push([key, value]);
		}
	}
	if (kept.length === 0) {
		parsed.search = "";
	} else {
		const nextParams = new URLSearchParams();
		for (const [key, value] of kept) {
			nextParams.append(key, value);
		}
		parsed.search = `?${nextParams.toString()}`;
	}

	return {
		url: parsed.toString(),
		host,
	};
}

export function sanitizeBookmarkTitle(rawTitle: string | undefined, rawUrl: string, sanitizedUrl: string): string {
	if (rawTitle === undefined) return sanitizedUrl;
	const trimmed = rawTitle.trim();
	if (trimmed.length === 0) return sanitizedUrl;
	const trimmedRawUrl = rawUrl.trim();
	if (trimmed === trimmedRawUrl) return sanitizedUrl;
	let replaced = rawTitle.replaceAll(rawUrl, sanitizedUrl).replaceAll(trimmedRawUrl, sanitizedUrl);
	replaced = replaced.replace(/https?:\/\/[^\s<>"')]+/giu, (match) => {
		const parsed = sanitizeBookmarkUrl(match);
		return parsed !== undefined ? parsed.url : match;
	});
	return replaced;
}
