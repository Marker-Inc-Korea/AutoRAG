import { createHash } from "node:crypto";

const digitsOf = (value: string): string => value.replace(/\D/g, "");

const IBAN_COUNTRY_LENGTHS: Readonly<Record<string, number>> = {
	AD: 24,
	AE: 23,
	AL: 28,
	AT: 20,
	AZ: 28,
	BA: 20,
	BE: 16,
	BG: 22,
	BH: 22,
	BI: 27,
	BR: 29,
	BY: 28,
	CH: 21,
	CR: 22,
	CY: 28,
	CZ: 24,
	DE: 22,
	DJ: 27,
	DK: 18,
	DO: 28,
	EE: 20,
	EG: 29,
	ES: 24,
	FI: 18,
	FK: 18,
	FO: 18,
	FR: 27,
	GB: 22,
	GE: 22,
	GI: 23,
	GL: 18,
	GR: 27,
	GT: 28,
	HR: 21,
	HU: 28,
	IE: 22,
	IL: 23,
	IQ: 23,
	IS: 26,
	IT: 27,
	JO: 30,
	KW: 30,
	KZ: 20,
	LB: 28,
	LC: 32,
	LI: 21,
	LT: 20,
	LU: 20,
	LV: 21,
	LY: 25,
	MC: 27,
	MD: 24,
	ME: 22,
	MK: 19,
	MN: 20,
	MR: 27,
	MT: 31,
	MU: 30,
	NI: 28,
	NL: 18,
	NO: 15,
	OM: 23,
	PK: 24,
	PL: 28,
	PS: 29,
	PT: 25,
	QA: 29,
	RO: 24,
	RS: 22,
	RU: 33,
	SA: 24,
	SC: 31,
	SD: 18,
	SE: 24,
	SI: 19,
	SK: 24,
	SM: 27,
	SO: 23,
	ST: 25,
	SV: 28,
	TL: 23,
	TN: 24,
	TR: 26,
	UA: 29,
	VA: 22,
	VG: 24,
	XK: 20,
	YE: 30,
};

const KR_RRN_WEIGHTS = [2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5] as const;
const KR_BRN_WEIGHTS = [1, 3, 7, 1, 3, 7, 1, 3, 5] as const;
const KR_CRN_WEIGHTS = [1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2] as const;
const KR_DRIVER_LICENSE_REGIONS = new Set([
	"11",
	"12",
	"13",
	"14",
	"15",
	"16",
	"17",
	"18",
	"19",
	"20",
	"21",
	"22",
	"23",
	"24",
	"25",
	"26",
	"28",
]);
const KR_VEHICLE_HANGUL = new Set([
	"가",
	"나",
	"다",
	"라",
	"마",
	"거",
	"너",
	"더",
	"러",
	"머",
	"버",
	"서",
	"어",
	"저",
	"고",
	"노",
	"도",
	"로",
	"모",
	"보",
	"소",
	"오",
	"조",
	"구",
	"누",
	"두",
	"루",
	"무",
	"부",
	"수",
	"우",
	"주",
	"바",
	"사",
	"아",
	"자",
	"배",
	"하",
	"허",
	"호",
	"외",
	"영",
	"준",
	"협",
	"대",
	"국",
	"합",
	"육",
	"해",
	"공",
]);
const KR_SINGLE_SURNAMES = new Set([
	"김",
	"이",
	"박",
	"최",
	"정",
	"강",
	"조",
	"윤",
	"장",
	"임",
	"한",
	"오",
	"서",
	"신",
	"권",
	"황",
	"안",
	"송",
	"전",
	"홍",
	"유",
	"고",
	"문",
	"양",
	"손",
	"배",
	"백",
	"허",
	"남",
	"심",
	"노",
	"하",
	"곽",
	"성",
	"차",
	"주",
	"우",
	"구",
	"민",
	"류",
	"나",
	"진",
	"지",
	"엄",
	"변",
	"채",
	"원",
	"방",
	"천",
	"공",
	"현",
	"함",
	"여",
	"염",
	"추",
	"도",
	"소",
	"석",
	"선",
	"설",
	"마",
	"길",
	"연",
	"위",
	"표",
	"명",
	"기",
	"반",
	"왕",
	"금",
	"옥",
	"육",
	"인",
	"맹",
	"제",
	"모",
	"탁",
	"국",
	"어",
	"은",
	"편",
	"용",
	"예",
	"경",
	"봉",
	"사",
	"부",
	"가",
	"복",
	"태",
	"목",
	"형",
	"피",
	"두",
	"감",
	"음",
	"빈",
	"동",
	"온",
	"호",
	"범",
	"팽",
	"승",
	"간",
	"상",
	"시",
	"단",
	"견",
	"당",
	"화",
	"창",
	"옹",
	"묵",
	"근",
	"삼",
	"수",
	"운",
	"을",
	"탄",
	"포",
	"엽",
	"비",
	"월",
	"갈",
	"내",
	"춘",
	"곡",
	"분",
	"후",
	"독",
	"초",
	"판",
	"필",
	"라",
	"려",
	"료",
	"륙",
	"륵",
	"린",
	"만",
	"매",
	"벽",
	"산",
	"순",
	"숭",
	"아",
	"악",
	"애",
	"야",
	"약",
	"외",
	"익",
	"자",
	"재",
	"종",
	"준",
	"직",
	"촉",
	"충",
	"치",
	"택",
	"토",
	"탕",
	"학",
	"항",
	"혜",
	"회",
	"휘",
]);
const KR_COMPOUND_SURNAMES = new Set([
	"남궁",
	"황보",
	"제갈",
	"사공",
	"선우",
	"독고",
	"동방",
	"서문",
	"어금",
	"장곡",
	"이매",
	"강전",
	"을지",
	"유전",
	"공손",
	"망절",
	"사마",
	"소봉",
]);
const KR_PERSON_STOPWORDS = new Set([
	"관계자",
	"관리자",
	"사용자",
	"운영자",
	"작성자",
	"수신인",
	"발신인",
	"수신자",
	"발신자",
	"대리인",
	"담당자",
	"상담원",
	"상담사",
	"신청인",
	"신청자",
	"구독자",
	"지원자",
	"이용자",
	"보호자",
	"고객명",
	"고객",
	"선생님",
	"교수님",
	"어머니",
	"아버지",
	"대표자",
	"대표이사",
	"임직원",
	"가입자",
	"페이지",
	"개발자",
	"학생회",
	"직장인",
	"한국인",
	"외국인",
	"계약자",
	"예금주",
	"명의자",
	"피보험자",
	"운전자",
	"승인자",
	"예약자",
	"소지자",
	"인수자",
	"여행자",
	"민원인",
	"청구인",
	"기안자",
	"결재자",
	"검토자",
	"보고자",
	"참석자",
	"위임자",
	"수임자",
	"출장자",
	"응답자",
	"조사자",
	"당사자",
	"고소인",
	"피의자",
	"피해자",
	"용의자",
	"참고인",
	"감정인",
	"신고자",
	"신고인",
	"수사관",
	"조사관",
	"평가자",
	"면담자",
	"추천인",
	"팀장",
	"과장",
	"부장",
	"차장",
	"대리",
	"사장",
	"회장",
	"이사",
	"상무",
	"전무",
	"실장",
	"소장",
	"원장",
	"본부장",
	"센터장",
	"지점장",
	"매니저",
	"변호사",
	"회계사",
	"세무사",
	"연구원",
	"선생",
	"교수",
	"박사",
	"의사",
	"간호사",
	"약사",
	"지도교수",
	"진료과",
	"안내사항",
	"방화벽",
	"호스트",
	"분류기",
	"상품명",
	"상호명",
	"문자열",
	"목적지",
	"마감일",
	"시작일",
	"연락처",
	"전화번호",
	"전화",
	"휴대폰",
	"휴대전화",
	"이메일",
	"주소",
	"거주지",
	"소재지",
	"배송지",
	"주민번호",
	"주민등록",
	"성별",
	"국적",
	"나이",
	"직책",
	"직위",
	"소속",
	"부서",
	"기관",
	"비고",
	"메모",
	"계좌",
	"계좌번호",
	"은행명",
	"생년월일",
	"서명",
	"날인",
	"직인",
	"인감",
	"정보",
	"내역",
	"확인",
	"동의",
	"김팀장",
	"이팀장",
	"박팀장",
	"최팀장",
	"정팀장",
	"강팀장",
	"김과장",
	"이과장",
	"박과장",
	"김부장",
	"이부장",
	"박부장",
	"김대리",
	"이대리",
	"박대리",
	"김대표",
	"이대표",
	"박대표",
	"김사장",
	"이사장",
	"박사장",
	"김교수",
	"이교수",
	"박교수",
]);

const CN_ID_WEIGHTS = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2] as const;
const CN_ID_CHECKS = "10X98765432";
const BASE58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
const BECH32_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l";
const BECH32_GENERATOR = [0x3b6a57b2, 0x26508e6d, 0x1ea119fa, 0x3d4233dd, 0x2a1462b3] as const;
const BECH32M_CONST = 0x2bc830a3;
const UK_NINO_BANNED_PREFIXES = new Set(["BG", "GB", "NK", "KN", "TN", "NT", "ZZ"]);

function isValidCalendarDate(year: number, month: number, day: number): boolean {
	if (month < 1 || month > 12 || day < 1 || day > 31) return false;
	const date = new Date(Date.UTC(year, month - 1, day));
	return date.getUTCFullYear() === year && date.getUTCMonth() === month - 1 && date.getUTCDate() === day;
}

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

export function ibanValid(value: string): boolean {
	const compact = value.replace(/[\s-]/g, "").toUpperCase();
	if (compact.length < 15 || compact.length > 34) return false;
	if (!/^[A-Z]{2}\d{2}[A-Z0-9]+$/.test(compact)) return false;
	const expectedLength = IBAN_COUNTRY_LENGTHS[compact.slice(0, 2)];
	if (expectedLength === undefined || compact.length !== expectedLength) return false;
	const rearranged = compact.slice(4) + compact.slice(0, 4);
	let numeric = "";
	for (const char of rearranged) {
		const code = char.charCodeAt(0);
		numeric += code >= 65 && code <= 90 ? String(code - 55) : char;
	}
	return BigInt(numeric) % 97n === 1n;
}

export function krBrnValid(value: string): boolean {
	const digits = digitsOf(value);
	if (digits.length !== 10) return false;
	let total = 0;
	for (let i = 0; i < 8; i++) {
		total += Number(digits[i]) * KR_BRN_WEIGHTS[i]!;
	}
	const ninthProduct = Number(digits[8]) * KR_BRN_WEIGHTS[8];
	total += Math.floor(ninthProduct / 10) + ninthProduct;
	const checkDigit = (10 - (total % 10)) % 10;
	return checkDigit === Number(digits[9]);
}

export function krCrnValid(value: string): boolean {
	const digits = digitsOf(value);
	if (digits.length !== 13) return false;
	let total = 0;
	for (let i = 0; i < 12; i++) {
		total += Number(digits[i]) * KR_CRN_WEIGHTS[i]!;
	}
	const checkDigit = (10 - (total % 10)) % 10;
	return checkDigit === Number(digits[12]);
}

function krNationalIdSum(digits: string): number {
	let sum = 0;
	for (let i = 0; i < 12; i++) {
		sum += Number(digits[i]) * KR_RRN_WEIGHTS[i]!;
	}
	return sum;
}

function krBirthYear(yy: number, genderDigit: number): number | null {
	if (genderDigit === 1 || genderDigit === 2 || genderDigit === 5 || genderDigit === 6) return 1900 + yy;
	if (genderDigit === 3 || genderDigit === 4 || genderDigit === 7 || genderDigit === 8) return 2000 + yy;
	return null;
}

export function krRrnValidate(value: string): boolean | null {
	const digits = digitsOf(value);
	if (digits.length !== 13) return false;
	const gender = Number(digits[6]);
	if (gender < 1 || gender > 4) return false;
	const year = krBirthYear(Number(digits.slice(0, 2)), gender);
	if (year === null) return false;
	if (!isValidCalendarDate(year, Number(digits.slice(2, 4)), Number(digits.slice(4, 6)))) return false;
	const region = Number(digits.slice(7, 9));
	if (region >= 0 && region <= 95) {
		const check = (11 - (krNationalIdSum(digits) % 11)) % 10;
		if (check === Number(digits[12])) return true;
	}
	return null;
}

export function krFrnValidate(value: string): boolean | null {
	const digits = digitsOf(value);
	if (digits.length !== 13) return false;
	const gender = Number(digits[6]);
	if (gender < 5 || gender > 8) return false;
	const year = krBirthYear(Number(digits.slice(0, 2)), gender);
	if (year === null) return false;
	if (!isValidCalendarDate(year, Number(digits.slice(2, 4)), Number(digits.slice(4, 6)))) return false;
	const region = Number(digits.slice(7, 9));
	if (region >= 0 && region <= 95) {
		const check = (13 - (krNationalIdSum(digits) % 11)) % 10;
		if (check === Number(digits[12])) return true;
	}
	return null;
}

export function krDriverLicenseValid(value: string): boolean {
	const digits = digitsOf(value);
	if (digits.length !== 12) return false;
	return KR_DRIVER_LICENSE_REGIONS.has(digits.slice(0, 2));
}

export function krVehicleValid(value: string): boolean {
	const match = /([0-9]{2,3})\s?([가-힣])\s?([0-9]{4})$/.exec(value.trim());
	if (match === null) return false;
	const purpose = match[2]!;
	const suffix = match[3]!;
	if (suffix === "0000") return false;
	return KR_VEHICLE_HANGUL.has(purpose);
}

export function krAccountDigitsValid(value: string): boolean {
	const digits = digitsOf(value);
	if (digits.length < 10 || digits.length > 16) return false;
	if (/^01[016789]\d{7,8}$/.test(digits)) return false;
	return true;
}

export function krPersonValid(value: string): boolean {
	const trimmed = value.trim();
	if (trimmed.length < 2 || trimmed.length > 4) return false;
	if (!/^[가-힣]{2,4}$/.test(trimmed)) return false;
	if (KR_PERSON_STOPWORDS.has(trimmed)) return false;
	if (trimmed.length >= 3 && KR_COMPOUND_SURNAMES.has(trimmed.slice(0, 2))) return true;
	return KR_SINGLE_SURNAMES.has(trimmed.slice(0, 1));
}

export function cnIdValid(value: string): boolean {
	const compact = value.replace(/\s/g, "").toUpperCase();
	if (!/^[1-9]\d{5}(?:18|19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dX]$/.test(compact)) {
		return false;
	}
	const year = Number(compact.slice(6, 10));
	const month = Number(compact.slice(10, 12));
	const day = Number(compact.slice(12, 14));
	if (!isValidCalendarDate(year, month, day)) return false;
	let sum = 0;
	for (let i = 0; i < 17; i++) {
		sum += Number(compact[i]) * CN_ID_WEIGHTS[i]!;
	}
	return CN_ID_CHECKS[sum % 11] === compact[17];
}

export function jpMyNumberValidate(value: string): boolean | null {
	const digits = digitsOf(value);
	if (digits.length !== 12) return false;
	let sum = 0;
	for (let n = 1; n <= 11; n++) {
		const digit = Number(digits[11 - n]);
		const weight = n <= 6 ? n + 1 : n - 5;
		sum += digit * weight;
	}
	const rem = sum % 11;
	const check = rem <= 1 ? 0 : 11 - rem;
	return check === Number(digits[11]) ? true : null;
}

export function usSsnValid(value: string): boolean {
	const digits = digitsOf(value);
	if (digits.length !== 9) return false;
	const area = digits.slice(0, 3);
	const group = digits.slice(3, 5);
	const serial = digits.slice(5, 9);
	if (area === "000" || area === "666" || area.startsWith("9")) return false;
	if (group === "00" || serial === "0000") return false;
	if (/^(\d)\1{8}$/.test(digits)) return false;
	return true;
}

export function usBankRoutingValid(value: string): boolean {
	const digits = digitsOf(value);
	if (digits.length !== 9) return false;
	const prefix = Number(digits.slice(0, 2));
	const validPrefix =
		(prefix >= 0 && prefix <= 12) ||
		(prefix >= 21 && prefix <= 32) ||
		(prefix >= 61 && prefix <= 72) ||
		prefix === 80;
	if (!validPrefix) return false;
	const d = [...digits].map(Number);
	const checksum = 3 * (d[0]! + d[3]! + d[6]!) + 7 * (d[1]! + d[4]! + d[7]!) + (d[2]! + d[5]! + d[8]!);
	return checksum % 10 === 0;
}

export function ukNinoValid(value: string): boolean {
	const compact = value.replace(/\s+/g, "").toUpperCase();
	if (!/^(?:QQ|[A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z])\d{6}[A-D]$/.test(compact)) return false;
	return !UK_NINO_BANNED_PREFIXES.has(compact.slice(0, 2));
}

function decodeBase58(input: string): Buffer | null {
	let value = 0n;
	let leadingZeros = 0;
	for (let i = 0; i < input.length; i++) {
		const char = input[i]!;
		if (char === "1" && value === 0n) {
			leadingZeros += 1;
			continue;
		}
		const idx = BASE58_ALPHABET.indexOf(char);
		if (idx < 0) return null;
		value = value * 58n + BigInt(idx);
	}
	const bytes: number[] = [];
	while (value > 0n) {
		bytes.push(Number(value & 0xffn));
		value >>= 8n;
	}
	bytes.reverse();
	return Buffer.from([...new Array<number>(leadingZeros).fill(0), ...bytes]);
}

function bech32Polymod(values: readonly number[]): number {
	let chk = 1;
	for (const value of values) {
		const top = chk >>> 25;
		chk = ((chk & 0x1ffffff) << 5) ^ value;
		for (let i = 0; i < 5; i++) {
			if (((top >>> i) & 1) !== 0) {
				chk ^= BECH32_GENERATOR[i]!;
			}
		}
	}
	return chk >>> 0;
}

function bech32HrpExpand(hrp: string): number[] {
	const out: number[] = [];
	for (let i = 0; i < hrp.length; i++) out.push(hrp.charCodeAt(i) >> 5);
	out.push(0);
	for (let i = 0; i < hrp.length; i++) out.push(hrp.charCodeAt(i) & 31);
	return out;
}

function validateBech32Address(address: string): boolean {
	for (let i = 0; i < address.length; i++) {
		const code = address.charCodeAt(i);
		if (code < 33 || code > 126) return false;
	}
	if (address.toLowerCase() !== address && address.toUpperCase() !== address) return false;
	const lower = address.toLowerCase();
	const sep = lower.lastIndexOf("1");
	if (sep < 1 || sep + 7 > lower.length || lower.length > 90) return false;
	const hrp = lower.slice(0, sep);
	if (hrp !== "bc") return false;
	const data: number[] = [];
	for (let i = sep + 1; i < lower.length; i++) {
		const idx = BECH32_CHARSET.indexOf(lower[i]!);
		if (idx < 0) return false;
		data.push(idx);
	}
	const polymod = bech32Polymod([...bech32HrpExpand(hrp), ...data]);
	const witnessVersion = data[0];
	if (witnessVersion === undefined) return false;
	if (witnessVersion === 0) return polymod === 1;
	if (witnessVersion >= 1 && witnessVersion <= 16) return polymod === BECH32M_CONST;
	return false;
}

export function btcAddressValid(value: string): boolean {
	if (value.startsWith("1") || value.startsWith("3")) {
		const decoded = decodeBase58(value);
		if (decoded === null || decoded.length < 5) return false;
		const payload = decoded.subarray(0, decoded.length - 4);
		const checksum = decoded.subarray(decoded.length - 4);
		const hash1 = createHash("sha256").update(payload).digest();
		const hash2 = createHash("sha256").update(hash1).digest();
		return hash2.subarray(0, 4).equals(checksum);
	}
	if (value.toLowerCase().startsWith("bc1")) {
		return validateBech32Address(value);
	}
	return false;
}

export function digitCountIn(...counts: number[]): (value: string) => boolean {
	return (value: string): boolean => counts.includes(digitsOf(value).length);
}
