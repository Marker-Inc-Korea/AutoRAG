import {
	btcAddressValid,
	cnIdValid,
	digitCountIn,
	ibanValid,
	isPaymentCardNumber,
	jpMyNumberValidate,
	krBrnValid,
	krDriverLicenseValid,
	krFrnValidate,
	krRrnValidate,
	usSsnValid,
} from "./validators.ts";

export type PiiLanguage = "ko" | "en" | "ja" | "zh" | "auto";
export type PiiRuleScope = "universal" | Exclude<PiiLanguage, "auto">;

export type PiiEntityType =
	| "SECRET"
	| "EMAIL"
	| "BANK_ACCOUNT"
	| "CRYPTO"
	| "CARD"
	| "IP_ADDR"
	| "MAC_ADDRESS"
	| "KR_RRN"
	| "KR_FRN"
	| "KR_BRN"
	| "KR_DRIVER_LICENSE"
	| "KR_PASSPORT"
	| "KR_PHONE"
	| "KR_ADDRESS"
	| "CN_ID"
	| "CN_PHONE"
	| "US_SSN"
	| "US_ITIN"
	| "US_PASSPORT"
	| "JP_MYNUMBER"
	| "JP_PHONE"
	| "JP_POSTAL"
	| "PHONE"
	| "ADDRESS"
	| (string & {});

export interface PiiPattern {
	readonly name: string;
	readonly regex: RegExp;
	readonly score: number;
}

export interface PiiRecognizer {
	readonly name: string;
	readonly entityType: PiiEntityType;
	readonly scope: PiiRuleScope;
	readonly patterns: readonly PiiPattern[];
	readonly context?: readonly string[];
	readonly validate?: (match: string) => boolean | null;
	readonly validatedScore?: number;
}

const SEP = "[-.\\s]?";
const NO_DIGIT_BEFORE = "(?<![\\d])";
const NO_DIGIT_AFTER = "(?![\\d])";

export const BUILTIN_PII_RECOGNIZERS: readonly PiiRecognizer[] = [
	{
		name: "SecretRecognizer",
		entityType: "SECRET",
		scope: "universal",
		patterns: [
			{
				name: "vendor-token",
				regex: /\bBearer\s+[A-Za-z0-9._~+/=-]{8,}|\bsk-[A-Za-z0-9_-]{16,}|\bgh[pousr]_[A-Za-z0-9]{20,}|\bAKIA[0-9A-Z]{16}\b|\bdz[ga]?_[A-Za-z0-9_-]{16,}|\bxox[baprs]-[A-Za-z0-9-]{10,}|\bAIza[0-9A-Za-z_-]{35}\b/gi,
				score: 0.95,
			},
		],
	},
	{
		name: "EmailRecognizer",
		entityType: "EMAIL",
		scope: "universal",
		patterns: [
			{
				name: "email",
				regex: /[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}/g,
				score: 0.85,
			},
		],
		context: ["email", "mail", "이메일", "메일"],
	},
	{
		name: "IbanRecognizer",
		entityType: "BANK_ACCOUNT",
		scope: "universal",
		patterns: [
			{
				name: "iban",
				regex: /\b[A-Z]{2}\d{2}(?:[ -]?[A-Z0-9]{4}){2,7}(?:[ -]?[A-Z0-9]{1,3})?\b/g,
				score: 0.5,
			},
		],
		context: ["iban", "bank", "account", "계좌", "송금", "wire"],
		validate: ibanValid,
		validatedScore: 1,
	},
	{
		name: "LabeledBankAccountRecognizer",
		entityType: "BANK_ACCOUNT",
		scope: "universal",
		patterns: [
			{
				name: "labeled-bank-account",
				regex: /(?:계좌\s*(?:번호)?|account\s*(?:number|no\.?|#)?|a\/c|口座\s*(?:番号)?|[账帐]号)\s*[:：]?\s*\d[\d-]{7,19}\d/gi,
				score: 0.8,
			},
		],
	},
	{
		name: "CryptoBtcRecognizer",
		entityType: "CRYPTO",
		scope: "universal",
		patterns: [
			{
				name: "bitcoin-address",
				regex: /(?<![A-Za-z0-9])(?:bc1[qpzry9x8gf2tvdw0s3jn54khce6mua7l]{25,87}|[13][a-km-zA-HJ-NP-Z1-9]{25,34})(?![A-Za-z0-9])/g,
				score: 0.5,
			},
		],
		context: ["wallet", "btc", "bitcoin", "crypto", "비트코인", "지갑"],
		validate: btcAddressValid,
		validatedScore: 1,
	},
	{
		name: "CryptoEthRecognizer",
		entityType: "CRYPTO",
		scope: "universal",
		patterns: [
			{
				name: "ethereum-address",
				regex: /(?<![A-Za-z0-9])0x[a-fA-F0-9]{40}(?![A-Za-z0-9])/g,
				score: 0.1,
			},
		],
		context: ["ethereum", "eth", "wallet", "crypto", "erc20", "erc-20", "이더리움", "지갑", "암호화폐"],
	},
	{
		name: "KrRrnRecognizer",
		entityType: "KR_RRN",
		scope: "ko",
		patterns: [
			{
				name: "kr-rrn",
				regex: new RegExp(
					`${NO_DIGIT_BEFORE}\\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\\d|3[01])-[1-4]\\d{6}${NO_DIGIT_AFTER}`,
					"g",
				),
				score: 0.5,
			},
		],
		context: ["주민등록번호", "주민번호", "주민", "korean rrn", "resident registration number", "rrn"],
		validate: krRrnValidate,
		validatedScore: 1,
	},
	{
		name: "KrFrnRecognizer",
		entityType: "KR_FRN",
		scope: "ko",
		patterns: [
			{
				name: "kr-frn",
				regex: new RegExp(
					`${NO_DIGIT_BEFORE}\\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\\d|3[01])-[5-8]\\d{6}${NO_DIGIT_AFTER}`,
					"g",
				),
				score: 0.5,
			},
		],
		context: ["외국인등록번호", "외국인번호", "korean frn", "foreigner registration number", "frn"],
		validate: krFrnValidate,
		validatedScore: 1,
	},
	{
		name: "KrBrnRecognizer",
		entityType: "KR_BRN",
		scope: "ko",
		patterns: [
			{
				name: "kr-brn",
				regex: /(?<!\d)\d{3}-\d{2}-\d{5}(?!\d)/g,
				score: 0.5,
			},
		],
		context: ["사업자등록번호", "사업자번호", "사업자", "korean brn", "business registration number", "brn"],
		validate: krBrnValid,
		validatedScore: 1,
	},
	{
		name: "KrDriverLicenseRecognizer",
		entityType: "KR_DRIVER_LICENSE",
		scope: "ko",
		patterns: [
			{
				name: "kr-driver-license",
				regex: /(?<!\d)\d{2}[- ]?\d{2}[- ]?\d{6}[- ]?\d{2}(?!\d)/g,
				score: 0.05,
			},
		],
		context: ["운전면허번호", "운전면허", "면허번호", "korean driver license", "driver license", "driver's license"],
		validate: krDriverLicenseValid,
		validatedScore: 0.05,
	},
	{
		name: "KrPassportRecognizer",
		entityType: "KR_PASSPORT",
		scope: "ko",
		patterns: [
			{
				name: "kr-passport-current",
				regex: /(?<![A-Z0-9a-z])[MmSsRrOoDd]\d{3}[A-Za-z]\d{4}(?![A-Z0-9a-z])/g,
				score: 0.1,
			},
			{
				name: "kr-passport-previous",
				regex: /(?<![A-Z0-9a-z])[MmSsRrOoDd]\d{8}(?![A-Z0-9a-z])/g,
				score: 0.05,
			},
		],
		context: ["여권번호", "대한민국 여권", "여권", "korean passport", "passport number", "passport"],
	},
	{
		name: "CnIdRecognizer",
		entityType: "CN_ID",
		scope: "zh",
		patterns: [
			{
				name: "cn-id",
				regex: /(?<!\d)[1-9]\d{5}(?:18|19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)/g,
				score: 0.5,
			},
		],
		context: ["身份证", "身份证号", "居民身份证", "citizen id"],
		validate: cnIdValid,
		validatedScore: 1,
	},
	{
		name: "UsSsnRecognizer",
		entityType: "US_SSN",
		scope: "en",
		patterns: [
			{
				name: "us-ssn",
				regex: /(?<!\d)(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?!\d)/g,
				score: 0.65,
			},
		],
		context: ["ssn", "social security", "social security number", "ss#"],
		validate: usSsnValid,
		validatedScore: 0.85,
	},
	{
		name: "UsItinRecognizer",
		entityType: "US_ITIN",
		scope: "en",
		patterns: [
			{
				name: "us-itin",
				regex: /(?<!\d)9\d{2}-[5-9]\d-\d{4}(?!\d)/g,
				score: 0.1,
			},
		],
		context: ["itin", "individual taxpayer", "taxpayer identification", "tax id"],
	},
	{
		name: "UsPassportRecognizer",
		entityType: "US_PASSPORT",
		scope: "en",
		patterns: [
			{
				name: "us-passport",
				regex: /(?<![A-Za-z0-9])[A-Z]?\d{8,9}(?![A-Za-z0-9])/g,
				score: 0.05,
			},
		],
		context: ["us passport", "u.s. passport", "passport number", "passport#", "passport"],
	},
	{
		name: "JpMyNumberRecognizer",
		entityType: "JP_MYNUMBER",
		scope: "ja",
		patterns: [
			{
				name: "jp-mynumber",
				regex: /(?<!\d)\d{4}[-\s]?\d{4}[-\s]?\d{4}(?!\d)/g,
				score: 0.05,
			},
		],
		context: ["マイナンバー", "個人番号", "my number", "mynumber"],
		validate: jpMyNumberValidate,
		validatedScore: 0.1,
	},
	{
		name: "CreditCardRecognizer",
		entityType: "CARD",
		scope: "universal",
		patterns: [
			{
				name: "payment-card",
				regex: /(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)/g,
				score: 0.5,
			},
		],
		context: ["card", "credit", "debit", "visa", "mastercard", "amex", "카드", "신용카드"],
		validate: isPaymentCardNumber,
		validatedScore: 0.9,
	},
	{
		name: "IpAddressRecognizer",
		entityType: "IP_ADDR",
		scope: "universal",
		patterns: [
			{
				name: "ipv4",
				regex: /(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])/g,
				score: 0.6,
			},
		],
		context: ["ip", "ipv4", "host", "server", "address", "아이피"],
	},
	{
		name: "MacAddressRecognizer",
		entityType: "MAC_ADDRESS",
		scope: "universal",
		patterns: [
			{
				name: "mac-address",
				regex: /(?<![A-Fa-f0-9:-])(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}(?![A-Fa-f0-9:-])/g,
				score: 0.1,
			},
		],
		context: ["mac", "mac address", "bssid", "hardware address", "맥주소", "물리적 주소"],
	},
	{
		name: "KrPhoneRecognizer",
		entityType: "KR_PHONE",
		scope: "ko",
		patterns: [
			{
				name: "kr-phone",
				regex: new RegExp(
					`(?:\\+82[-\\s]?(?:10|2|[3-6]\\d)|${NO_DIGIT_BEFORE}0(?:1[016-9]|2|[3-6][1-5]))${SEP}\\d{3,4}${SEP}\\d{4}${NO_DIGIT_AFTER}`,
					"g",
				),
				score: 0.78,
			},
		],
		context: ["전화", "전화번호", "연락처", "휴대폰", "핸드폰", "tel", "phone", "mobile"],
	},
	{
		name: "CnPhoneRecognizer",
		entityType: "CN_PHONE",
		scope: "zh",
		patterns: [
			{
				name: "cn-phone",
				regex: new RegExp(
					`(?:\\+?86[-\\s]?)?${NO_DIGIT_BEFORE}1[3-9]\\d${SEP}\\d{4}${SEP}\\d{4}${NO_DIGIT_AFTER}`,
					"g",
				),
				score: 0.76,
			},
		],
		context: ["手机", "电话", "联系方式", "phone", "mobile"],
	},
	{
		name: "JpPhoneRecognizer",
		entityType: "JP_PHONE",
		scope: "ja",
		patterns: [
			{
				name: "jp-phone",
				regex: new RegExp(
					`(?:\\+81[-\\s]?\\d{1,4}|${NO_DIGIT_BEFORE}0(?:1[1-9]|[2-9]\\d{0,3}))[-‐ー\\s]\\d{1,4}[-‐ー\\s]\\d{4}${NO_DIGIT_AFTER}|${NO_DIGIT_BEFORE}0[789]0\\d{8}${NO_DIGIT_AFTER}`,
					"g",
				),
				score: 0.72,
			},
		],
		context: ["電話", "電話番号", "携帯", "tel", "phone"],
		validate: digitCountIn(10, 11, 12, 13),
		validatedScore: 0.72,
	},
	{
		name: "PhoneRecognizer",
		entityType: "PHONE",
		scope: "en",
		patterns: [
			{
				name: "intl-or-us-phone",
				regex: /(?<![\w.])(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)|\+\d{1,3}[-.\s]?\(?\d{1,4}\)?(?:[-.\s]?\d{2,4}){2,4}(?!\d)/g,
				score: 0.7,
			},
		],
		context: ["phone", "call", "tel", "mobile", "cell", "contact"],
		validate: digitCountIn(10, 11, 12, 13, 14, 15),
		validatedScore: 0.7,
	},
	{
		name: "JpPostalRecognizer",
		entityType: "JP_POSTAL",
		scope: "ja",
		patterns: [
			{
				name: "jp-postal",
				regex: /〒\s?\d{3}-?\d{4}/g,
				score: 0.75,
			},
		],
		context: ["郵便番号", "住所", "postal"],
	},
	{
		name: "KrAddressRecognizer",
		entityType: "KR_ADDRESS",
		scope: "ko",
		patterns: [
			{
				name: "kr-address",
				regex: /(?:[가-힣]+(?:특별시|광역시|특별자치시|특별자치도|도)\s*)?(?:[가-힣]+(?:시|군|구)\s*){1,2}(?:[가-힣0-9]+(?:로|길)\s?\d+(?:-\d+)?(?:\s*(?:\d+층|[가-힣0-9]+동\s*\d+호|\d+호))*|[가-힣0-9]+(?:동|읍|면|리)\s*\d+(?:-\d+)?(?:번지)?)/g,
				score: 0.75,
			},
		],
		context: ["주소", "거주지", "소재지", "address"],
	},
	{
		name: "AddressRecognizer",
		entityType: "ADDRESS",
		scope: "en",
		patterns: [
			{
				name: "us-street-address",
				regex: /\b\d{1,6}\s+(?:[A-Z][A-Za-z0-9.]*\s+){1,4}(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Place|Pl)\b\.?(?:,?\s*(?:Apt|Suite|Ste|Unit|#)\s*\w+)?/g,
				score: 0.75,
			},
		],
		context: ["address", "street", "residence", "location"],
	},
];
