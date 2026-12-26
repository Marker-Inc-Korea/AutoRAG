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
const CN_ID_WEIGHTS = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2] as const;
const CN_ID_CHECKS = "10X98765432";
const BASE58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
const BECH32_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l";
const BECH32_GENERATOR = [0x3b6a57b2, 0x26508e6d, 0x1ea119fa, 0x3d4233dd, 0x2a1462b3] as const;
const BECH32M_CONST = 0x2bc830a3;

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
