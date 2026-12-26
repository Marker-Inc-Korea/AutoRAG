import {
	btcAddressValid,
	cnIdValid,
	digitCountIn,
	ibanValid,
	isPaymentCardNumber,
	jpMyNumberValidate,
	krAccountDigitsValid,
	krBrnValid,
	krCrnValid,
	krDriverLicenseValid,
	krFrnValidate,
	krPersonValid,
	krRrnValidate,
	krVehicleValid,
	ukNinoValid,
	usBankRoutingValid,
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
	| "KR_CRN"
	| "KR_DRIVER_LICENSE"
	| "KR_PASSPORT"
	| "KR_PHONE"
	| "KR_ADDRESS"
	| "KR_VEHICLE"
	| "KR_MEDICAL_INSURANCE"
	| "KR_COURT_CASE"
	| "KR_PERSON"
	| "CN_ID"
	| "CN_PHONE"
	| "US_SSN"
	| "US_ITIN"
	| "US_PASSPORT"
	| "US_BANK_ROUTING"
	| "UK_NINO"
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
	readonly captureGroup?: number;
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

const SEP_OPT = "[-.\\s]?";
const SEP_REQ = "[-.\\s]";
const NO_DIGIT_BEFORE = "(?<![\\d])";
const NO_DIGIT_AFTER = "(?![\\d])";

const KR_BANK_NAMES = [
	"NH농협은행",
	"IBK기업은행",
	"KDB산업은행",
	"BNK부산은행",
	"BNK경남은행",
	"DGB대구은행",
	"Sh수협은행",
	"JB제주은행",
	"KEB하나은행",
	"KB국민은행",
	"SC제일은행",
	"스탠다드차타드",
	"우정사업본부",
	"신용협동조합",
	"수산업협동조합",
	"농업협동조합",
	"국민은행",
	"신한은행",
	"우리은행",
	"하나은행",
	"기업은행",
	"농협은행",
	"수협은행",
	"제일은행",
	"씨티은행",
	"한국씨티",
	"외환은행",
	"카카오뱅크",
	"카카오페이",
	"토스뱅크",
	"토스뱅킹",
	"토스페이",
	"케이뱅크",
	"네이버페이",
	"부산은행",
	"대구은행",
	"경남은행",
	"광주은행",
	"전북은행",
	"제주은행",
	"산업은행",
	"수출입은행",
	"한국은행",
	"새마을금고",
	"MG새마을",
	"NH농협",
	"Sh수협",
	"BNK부산",
	"BNK경남",
	"DGB대구",
	"JB제주",
	"KDB산업",
	"우체국",
	"카뱅",
	"K뱅크",
	"농협",
	"수협",
	"신협",
	"국민",
	"신한",
	"우리",
	"하나",
	"IBK",
	"KEB",
	"KB",
	"NH",
].join("|");

const KR_PROVINCES =
	"(?:[가-힣]+(?:특별시|광역시|특별자치시|특별자치도|도)|서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주)";

const KR_BLDG_SUFFIX =
	"빌딩|타워|센터|스퀘어|플라자|프라자|오피스텔|아파트|맨션|하이츠|캐슬|팰리스|레지던스|펜트하우스|자이|래미안|푸르지오|더샵|아이파크|힐스테이트|디에이치|위브|센트레빌|롯데캐슬";

const KR_COURT_CASE_CODES = [
	"가합",
	"가단",
	"가소",
	"카합",
	"카단",
	"카기",
	"고합",
	"고단",
	"고정",
	"고약",
	"고전",
	"형보",
	"구합",
	"구단",
	"구약",
	"드합",
	"드단",
	"수단",
	"수합",
	"후단",
	"후합",
	"헌가",
	"헌나",
	"헌다",
	"헌라",
	"헌마",
	"헌바",
	"나",
	"다",
	"차",
	"머",
	"노",
	"도",
	"초",
	"누",
	"두",
	"르",
	"므",
	"호",
	"자",
	"보",
	"사",
	"허",
	"라",
	"마",
	"바",
].join("|");

const KR_NAME_FIELDS = [
	"보내는\\s*사람",
	"보낸\\s*사람",
	"받는\\s*사람",
	"보험계약자",
	"피보험자",
	"피조사자",
	"피고소인",
	"피평가자",
	"피면담자",
	"피추천인",
	"성명",
	"성함",
	"이름",
	"계약자",
	"예금주",
	"명의자",
	"대표자",
	"신청인",
	"신청자",
	"민원인",
	"청구인",
	"기안자",
	"결재자",
	"검토자",
	"보고자",
	"담당자",
	"작성자",
	"보호자",
	"대리인",
	"참석자",
	"위임자",
	"수임자",
	"출장자",
	"응답자",
	"조사자",
	"당사자",
	"원고",
	"피고",
	"고소인",
	"수신자",
	"발신자",
	"환자",
	"피의자",
	"피해자",
	"용의자",
	"참고인",
	"증인",
	"감정인",
	"신고자",
	"신고인",
	"운전자",
	"승인자",
	"예약자",
	"소지자",
	"인수자",
	"여행자",
].join("|");

const KR_TITLES = [
	"대표이사",
	"부사장",
	"본부장",
	"센터장",
	"지점장",
	"그룹장",
	"부교수",
	"조교수",
	"전임강사",
	"선임연구원",
	"책임연구원",
	"수석연구원",
	"전문연구원",
	"공인회계사",
	"감정평가사",
	"선생님",
	"변호사",
	"법무사",
	"공증인",
	"회계사",
	"세무사",
	"변리사",
	"관세사",
	"노무사",
	"연구원",
	"매니저",
	"간호사",
	"한의사",
	"대표",
	"사장",
	"회장",
	"전무",
	"상무",
	"이사",
	"팀장",
	"실장",
	"소장",
	"원장",
	"부장",
	"차장",
	"과장",
	"대리",
	"주임",
	"사원",
	"교수",
	"강사",
	"박사",
	"의사",
	"약사",
	"교사",
	"교장",
	"교감",
].join("|");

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
		name: "KrBankAccountRecognizer",
		entityType: "BANK_ACCOUNT",
		scope: "ko",
		patterns: [
			{
				name: "kr-bank-before",
				regex: new RegExp(
					`(?:(?<!\\w)|(?<=[가-힣]))(?:${KR_BANK_NAMES})\\s*(?:[:：=]\\s*)?(\\d{2,6}(?:-\\d{1,8}){1,3}|\\d{10,16})(?!\\d|-)`,
					"g",
				),
				score: 0.85,
				captureGroup: 1,
			},
			{
				name: "kr-bank-after",
				regex: new RegExp(
					`(?<![\\d-])(\\d{2,6}(?:-\\d{1,8}){1,3})(?=\\s*(?:,\\s*)?(?:${KR_BANK_NAMES})(?:으로|로|에서|에|의|은|는|이|가|을|를|도|만|입니다)?(?![가-힣A-Za-z0-9]))`,
					"g",
				),
				score: 0.85,
				captureGroup: 1,
			},
		],
		validate: krAccountDigitsValid,
		validatedScore: 0.88,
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
				name: "kr-rrn-hyphen",
				regex: new RegExp(
					`${NO_DIGIT_BEFORE}\\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\\d|3[01])-[1-4]\\d{6}${NO_DIGIT_AFTER}`,
					"g",
				),
				score: 0.5,
			},
			{
				name: "kr-rrn-compact",
				regex: new RegExp(
					`${NO_DIGIT_BEFORE}\\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\\d|3[01])[1-4]\\d{6}${NO_DIGIT_AFTER}`,
					"g",
				),
				score: 0.1,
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
				name: "kr-frn-hyphen",
				regex: new RegExp(
					`${NO_DIGIT_BEFORE}\\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\\d|3[01])-[5-8]\\d{6}${NO_DIGIT_AFTER}`,
					"g",
				),
				score: 0.5,
			},
			{
				name: "kr-frn-compact",
				regex: new RegExp(
					`${NO_DIGIT_BEFORE}\\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\\d|3[01])[5-8]\\d{6}${NO_DIGIT_AFTER}`,
					"g",
				),
				score: 0.1,
			},
		],
		context: ["외국인등록번호", "외국인번호", "korean frn", "foreigner registration number", "frn"],
		validate: krFrnValidate,
		validatedScore: 1,
	},
	{
		name: "KrCrnRecognizer",
		entityType: "KR_CRN",
		scope: "ko",
		patterns: [
			{
				name: "kr-crn",
				regex: /(?<!\d)\d{6}-\d{7}(?!\d)/g,
				score: 0.45,
			},
		],
		context: ["법인등록번호", "법인번호", "법인", "corporate registration"],
		validate: krCrnValid,
		validatedScore: 0.48,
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
		context: ["여권번호", "대한민국 여권", "여권", "구여권", "korean passport", "passport number", "passport"],
	},
	{
		name: "KrVehicleRecognizer",
		entityType: "KR_VEHICLE",
		scope: "ko",
		patterns: [
			{
				name: "kr-vehicle-plate",
				regex: /(?<![0-9가-힣])\d{2,3}[ \t]?[가-힣][ \t]?\d{4}(?!\d|[ \t]*(?:원|달러|엔|위안|유로|억|만|천|백|조|%|퍼센트|포인트|건|명|년|월|일|시간|분|초|톤|kg|km|mm|m|g))/g,
				score: 0.65,
			},
		],
		context: ["차량번호", "차량", "자동차", "번호판", "주차", "렌터카", "vehicle", "plate"],
		validate: krVehicleValid,
		validatedScore: 0.72,
	},
	{
		name: "KrMedicalInsuranceRecognizer",
		entityType: "KR_MEDICAL_INSURANCE",
		scope: "ko",
		patterns: [
			{
				name: "kr-medical-insurance",
				regex: /(?<![\d-])(?:\d-\d{10}|\d{11})(?![\d-])/g,
				score: 0.1,
			},
		],
		context: ["건강보험증번호", "건강보험증", "건강보험", "의료보험", "보험증", "건보번호", "건보"],
	},
	{
		name: "KrCourtCaseRecognizer",
		entityType: "KR_COURT_CASE",
		scope: "ko",
		patterns: [
			{
				name: "kr-court-case",
				regex: new RegExp(`(?<![0-9가-힣])(?:19|20)\\d{2}(?:${KR_COURT_CASE_CODES})\\d{1,6}(?![0-9가-힣])`, "g"),
				score: 0.75,
			},
		],
		context: ["사건번호", "사건", "법원", "판결", "소송", "원고", "피고"],
	},
	{
		name: "KrPersonRecognizer",
		entityType: "KR_PERSON",
		scope: "ko",
		patterns: [
			{
				name: "kr-person-field",
				regex: new RegExp(
					`(?<![가-힣A-Za-z0-9_])(?:${KR_NAME_FIELDS})(?:[ \\t]*\\((?:한글|국문|실명)\\))?(?:[ \\t]*[:：=|][ \\t]*|[ \\t]+)([가-힣]{2,4})(?![가-힣])`,
					"g",
				),
				score: 0.85,
				captureGroup: 1,
			},
			{
				name: "kr-person-honorific",
				regex: /(?<![가-힣A-Za-z0-9_@])([가-힣]{3,4})(?=[ \t]{0,2}(?:님|씨)(?![가-힣A-Za-z0-9_]))/g,
				score: 0.75,
				captureGroup: 1,
			},
			{
				name: "kr-person-title",
				regex: new RegExp(
					`(?<![가-힣A-Za-z0-9_])([가-힣]{2,4})(?=[ \\t]+(?:${KR_TITLES})(?:님|씨)?(?:은|는|이|가|을|를|과|와|의|에게|께서|께|에|도|만)?(?![가-힣A-Za-z0-9_]))`,
					"g",
				),
				score: 0.78,
				captureGroup: 1,
			},
			{
				name: "kr-person-intro",
				regex: /(?<![가-힣A-Za-z0-9_])(?:저는|나는|제[ \t]*이름은)[ \t]+([가-힣]{2,4})(?=(?:입니다|이에요|예요|이라고[ \t]*합니다)(?![가-힣]))/g,
				score: 0.82,
				captureGroup: 1,
			},
		],
		validate: krPersonValid,
		validatedScore: 0.85,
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
		name: "UsBankRoutingRecognizer",
		entityType: "US_BANK_ROUTING",
		scope: "en",
		patterns: [
			{
				name: "us-aba-routing",
				regex: /(?<!\d)\d{9}(?!\d)/g,
				score: 0.1,
			},
		],
		context: ["routing", "aba", "aba routing", "routing number", "ach", "wire"],
		validate: usBankRoutingValid,
		validatedScore: 0.1,
	},
	{
		name: "UkNinoRecognizer",
		entityType: "UK_NINO",
		scope: "en",
		patterns: [
			{
				name: "uk-nino",
				regex: /(?<![A-Za-z0-9])(?:QQ|[A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z])\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D](?![A-Za-z0-9])/g,
				score: 0.5,
			},
		],
		context: ["nino", "national insurance", "ni number", "uk"],
		validate: ukNinoValid,
		validatedScore: 0.85,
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
		context: ["card", "credit", "debit", "visa", "mastercard", "amex", "카드", "신용카드", "법인카드"],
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
				regex: /(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?!(?:\.\d|\d))/g,
				score: 0.6,
			},
			{
				name: "ipv6",
				regex: /(?<![A-Fa-f0-9:])(?:(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}|(?:[0-9A-Fa-f]{1,4}:){1,6}:[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4}){0,5})(?![A-Fa-f0-9:])/g,
				score: 0.75,
			},
		],
		context: ["ip", "ipv4", "ipv6", "host", "server", "address", "아이피"],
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
				name: "kr-phone-mobile-and-intl",
				regex: new RegExp(
					`(?:(?:\\(\\+82\\)|\\+82|0082)[-\\s]?(?:1[016-9]|2|[3-6]\\d|70)${SEP_OPT}|${NO_DIGIT_BEFORE}01[016-9]${SEP_OPT})\\d{3,4}${SEP_OPT}\\d{4}${NO_DIGIT_AFTER}`,
					"g",
				),
				score: 0.8,
			},
			{
				name: "kr-phone-paren-area",
				regex: new RegExp(
					`(?<![0-9A-Za-z])\\((?:01[016-9]|02|03[1-3]|04[1-4]|05[1-5]|06[1-4]|070)\\)${SEP_OPT}\\d{3,4}${SEP_OPT}\\d{4}${NO_DIGIT_AFTER}`,
					"g",
				),
				score: 0.82,
			},
			{
				name: "kr-phone-landline-voip",
				regex: new RegExp(
					`${NO_DIGIT_BEFORE}0(?:2|3[1-3]|4[1-4]|5[1-5]|6[1-4]|70)${SEP_REQ}\\d{3,4}${SEP_REQ}\\d{4}${NO_DIGIT_AFTER}`,
					"g",
				),
				score: 0.78,
			},
		],
		context: ["전화", "전화번호", "연락처", "휴대폰", "핸드폰", "비상연락처", "회사전화", "tel", "phone", "mobile"],
	},
	{
		name: "CnPhoneRecognizer",
		entityType: "CN_PHONE",
		scope: "zh",
		patterns: [
			{
				name: "cn-phone",
				regex: new RegExp(
					`(?:\\+?86[-\\s]?)?${NO_DIGIT_BEFORE}1[3-9]\\d${SEP_OPT}\\d{4}${SEP_OPT}\\d{4}${NO_DIGIT_AFTER}`,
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
				regex: new RegExp(
					`(?:${KR_PROVINCES}\\s+)?(?:[가-힣]{1,8}(?:시|군|구)\\s*){1,2}(?:[가-힣0-9]+(?:대로|로|길)(?:\\s*\\d+번길)?\\s?\\d+(?:-\\d+)?(?:(?:\\s+|\\s*,\\s*)(?:[가-힣A-Za-z0-9]*(?:${KR_BLDG_SUFFIX})|(?:지하|지상)?\\s*\\d+층|[가-힣A-Za-z0-9]+동\\s*\\d+호실?|\\d+호실?))*|[가-힣0-9]+(?:동|읍|면|리)\\s*\\d+(?:-\\d+)?(?:번지)?)`,
					"g",
				),
				score: 0.78,
			},
		],
		context: ["주소", "거주지", "소재지", "배송지", "자택", "address"],
	},
	{
		name: "AddressRecognizer",
		entityType: "ADDRESS",
		scope: "en",
		patterns: [
			{
				name: "us-street-address",
				regex: /\b\d{1,6}\s+(?:[A-Z][A-Za-z0-9.]*\s+){1,4}(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Place|Pl|Terrace|Ter|Parkway|Pkwy|Circle|Cir|Square|Sq|Trail|Trl|Highway|Hwy|Freeway|Fwy|Expressway|Expy|Turnpike|Tpke|Broadway|Spur|Ridge|Rdg)\b\.?(?:,?\s*(?:Apt|Suite|Ste|Unit|#)\s*\w+)?/g,
				score: 0.75,
			},
		],
		context: ["address", "street", "residence", "location"],
	},
];
