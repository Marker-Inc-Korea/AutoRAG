export type PiiLanguage = "ko" | "en" | "ja" | "zh" | "auto";
export type PiiRuleScope = "universal" | Exclude<PiiLanguage, "auto">;

export interface PiiRule {
	readonly label: string;
	readonly scope: PiiRuleScope;
	readonly pattern: RegExp;
	readonly validate?: (match: string) => boolean;
}

const digitsOf = (value: string): string => value.replace(/\D/g, "");

export function luhnValid(value: string): boolean {
	const digits = digitsOf(value);
	if (digits.length < 13 || digits.length > 19) return false;
	let sum = 0;
	for (let i = 0; i < digits.length; i++) {
		let digit = Number(digits[digits.length - 1 - i]);
		if (i % 2 === 1) {
			digit *= 2;
			if (digit > 9) digit -= 9;
		}
		sum += digit;
	}
	return sum % 10 === 0;
}

export function isPaymentCardNumber(value: string): boolean {
	const digits = digitsOf(value);
	const len = digits.length;
	if (len < 13 || len > 19 || !luhnValid(digits)) return false;
	if (digits.startsWith("4")) return len === 13 || len === 16 || len === 19;
	if (/^(?:5[1-5]|2(?:22[1-9]|2[3-9]\d|[3-6]\d\d|7[01]\d|720))/.test(digits)) return len === 16;
	if (/^3[47]/.test(digits)) return len === 15;
	if (/^(?:6011|65|64[4-9]|622(?:12[6-9]|1[3-9]\d|[2-8]\d\d|9[01]\d|92[0-5]))/.test(digits)) {
		return len >= 16 && len <= 19;
	}
	if (/^35(?:2[89]|[3-8]\d)/.test(digits)) return len >= 16 && len <= 19;
	if (/^3(?:0[0-5]|095|[689])/.test(digits)) return len >= 14 && len <= 19;
	if (/^(?:62|81)/.test(digits)) return len >= 16 && len <= 19;
	if (/^(?:5018|5020|5038|5893|6304|6759|676[1-3])/.test(digits)) return len >= 13 && len <= 19;
	if (/^220[0-4]/.test(digits)) return len >= 16 && len <= 19;
	if (digits.startsWith("9")) return len === 16;
	return false;
}

function ibanValid(value: string): boolean {
	const compact = value.replace(/\s/g, "").toUpperCase();
	if (compact.length < 15 || compact.length > 34) return false;
	const rearranged = compact.slice(4) + compact.slice(0, 4);
	let remainder = 0;
	for (const char of rearranged) {
		const code = char >= "A" ? char.charCodeAt(0) - 55 : Number(char);
		remainder = Number(`${remainder}${code}`) % 97;
	}
	return remainder === 1;
}

const digitCountIn =
	(...counts: number[]) =>
	(value: string): boolean =>
		counts.includes(digitsOf(value).length);

const SEP = "[-.\\s]?";
const NO_DIGIT_BEFORE = "(?<![\\d])";
const NO_DIGIT_AFTER = "(?![\\d])";

export const PII_RULES: readonly PiiRule[] = [
	{
		label: "SECRET",
		scope: "universal",
		pattern:
			/\bBearer\s+[A-Za-z0-9._~+/=-]{8,}|\bsk-[A-Za-z0-9_-]{16,}|\bghp_[A-Za-z0-9]{20,}|\bAKIA[0-9A-Z]{16}\b|\bdz_[A-Za-z0-9_-]{16,}/gi,
	},
	{
		label: "EMAIL",
		scope: "universal",
		pattern: /[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}/g,
	},
	{
		label: "BANK_ACCOUNT",
		scope: "universal",
		pattern: /\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b/g,
		validate: ibanValid,
	},
	{
		label: "BANK_ACCOUNT",
		scope: "universal",
		pattern:
			/(?:계좌\s*(?:번호)?|account\s*(?:number|no\.?|#)?|a\/c|口座\s*(?:番号)?|[账帐]号)\s*[:：]?\s*\d[\d-]{7,19}\d/gi,
	},
	{
		label: "KR_RRN",
		scope: "ko",
		pattern: new RegExp(
			`${NO_DIGIT_BEFORE}\\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\\d|3[01])-[1-8]\\d{6}${NO_DIGIT_AFTER}`,
			"g",
		),
	},
	{
		label: "CN_ID",
		scope: "zh",
		pattern: /(?<!\d)[1-9]\d{5}(?:18|19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)/g,
	},
	{
		label: "US_SSN",
		scope: "en",
		pattern: /(?<!\d)(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?!\d)/g,
	},
	{
		label: "JP_MYNUMBER",
		scope: "ja",
		pattern: /(?<=(?:マイナンバー|個人番号|My\s?Number)[^\d\n]{0,12})\d{4}[-\s]?\d{4}[-\s]?\d{4}(?!\d)/gi,
	},
	{ label: "KR_BRN", scope: "ko", pattern: /(?<!\d)\d{3}-\d{2}-\d{5}(?!\d)/g },
	{ label: "CARD", scope: "universal", pattern: /(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)/g, validate: isPaymentCardNumber },
	{
		label: "IP_ADDR",
		scope: "universal",
		pattern: /(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])/g,
	},
	{
		label: "KR_PHONE",
		scope: "ko",
		pattern: new RegExp(
			`(?:\\+82[-\\s]?(?:10|2|[3-6]\\d)|${NO_DIGIT_BEFORE}0(?:1[016-9]|2|[3-6][1-5]))${SEP}\\d{3,4}${SEP}\\d{4}${NO_DIGIT_AFTER}`,
			"g",
		),
	},
	{
		label: "CN_PHONE",
		scope: "zh",
		pattern: new RegExp(
			`(?:\\+?86[-\\s]?)?${NO_DIGIT_BEFORE}1[3-9]\\d${SEP}\\d{4}${SEP}\\d{4}${NO_DIGIT_AFTER}`,
			"g",
		),
	},
	{
		label: "JP_PHONE",
		scope: "ja",
		pattern: new RegExp(
			`(?:\\+81[-\\s]?\\d{1,4}|${NO_DIGIT_BEFORE}0\\d{1,4})[-‐ー\\s]\\d{1,4}[-‐ー\\s]\\d{4}${NO_DIGIT_AFTER}|${NO_DIGIT_BEFORE}0[789]0\\d{8}${NO_DIGIT_AFTER}`,
			"g",
		),
		validate: digitCountIn(10, 11, 12, 13),
	},
	{
		label: "PHONE",
		scope: "en",
		pattern:
			/(?<![\w.])(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)|\+\d{1,3}[-.\s]?\(?\d{1,4}\)?(?:[-.\s]?\d{2,4}){2,4}(?!\d)/g,
		validate: digitCountIn(10, 11, 12, 13, 14, 15),
	},
	{ label: "JP_POSTAL", scope: "ja", pattern: /〒\s?\d{3}-?\d{4}/g },
	{
		label: "KR_ADDRESS",
		scope: "ko",
		pattern:
			/(?:[가-힣]+(?:특별시|광역시|특별자치시|특별자치도|도)\s*)?(?:[가-힣]+(?:시|군|구)\s*){1,2}(?:[가-힣0-9]+(?:로|길)\s?\d+(?:-\d+)?(?:\s*(?:\d+층|[가-힣0-9]+동\s*\d+호|\d+호))*|[가-힣0-9]+(?:동|읍|면|리)\s*\d+(?:-\d+)?(?:번지)?)/g,
	},
	{
		label: "ADDRESS",
		scope: "en",
		pattern:
			/\b\d{1,6}\s+(?:[A-Z][A-Za-z0-9.]*\s+){1,4}(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Place|Pl)\b\.?(?:,?\s*(?:Apt|Suite|Ste|Unit|#)\s*\w+)?/g,
	},
];
