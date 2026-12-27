import { performance } from "node:perf_hooks";
import { analyzePii, anonymizePii, type PiiLanguage } from "../../src/privacy/pii/index.ts";

interface GoldSpan {
	readonly entityType: string;
	readonly text: string;
}

interface BenchmarkDoc {
	readonly id: string;
	readonly lang: "ko" | "en";
	readonly domain: string;
	readonly text: string;
	readonly gold: readonly GoldSpan[];
}

interface ResolvedSpan {
	readonly entityType: string;
	readonly start: number;
	readonly end: number;
	readonly text: string;
}

const KO_DOCS: readonly BenchmarkDoc[] = [
	{
		id: "ko-hr-01",
		lang: "ko",
		domain: "hr",
		text: "성명: 홍길동\n주민등록번호: 900101-1234568\n연락처: 010-9876-5432\n이메일: gildong@company.co.kr\n주소: 서울특별시 강남구 테헤란로 152 10층",
		gold: [
			{ entityType: "KR_PERSON", text: "홍길동" },
			{ entityType: "KR_RRN", text: "900101-1234568" },
			{ entityType: "KR_PHONE", text: "010-9876-5432" },
			{ entityType: "EMAIL", text: "gildong@company.co.kr" },
			{ entityType: "KR_ADDRESS", text: "서울특별시 강남구 테헤란로 152 10층" },
		],
	},
	{
		id: "ko-hr-02",
		lang: "ko",
		domain: "hr",
		text: "지원자 성함: 김다은 / 휴대폰 01012345678 / 비상연락처 (02) 555-1234 / 거주지: 서울 강남구 역삼동 123-45",
		gold: [
			{ entityType: "KR_PERSON", text: "김다은" },
			{ entityType: "KR_PHONE", text: "01012345678" },
			{ entityType: "KR_PHONE", text: "(02) 555-1234" },
			{ entityType: "KR_ADDRESS", text: "서울 강남구 역삼동 123-45" },
		],
	},
	{
		id: "ko-hr-03",
		lang: "ko",
		domain: "hr",
		text: "외국인 직원 등록: 예금주 박민수, 외국인등록번호 900101-5234561, 여권번호 M123A4567, 급여계좌 신한은행 110-123-456789",
		gold: [
			{ entityType: "KR_PERSON", text: "박민수" },
			{ entityType: "KR_FRN", text: "900101-5234561" },
			{ entityType: "KR_PASSPORT", text: "M123A4567" },
			{ entityType: "BANK_ACCOUNT", text: "110-123-456789" },
		],
	},
	{
		id: "ko-contract-01",
		lang: "ko",
		domain: "contract",
		text: "계약자: 이철수\n사업자등록번호: 220-81-62517\n법인등록번호: 130111-0006246\n입금계좌: 우리은행 1002-123-456789 / 카카오뱅크 3333-01-1234567",
		gold: [
			{ entityType: "KR_PERSON", text: "이철수" },
			{ entityType: "KR_BRN", text: "220-81-62517" },
			{ entityType: "KR_CRN", text: "130111-0006246" },
			{ entityType: "BANK_ACCOUNT", text: "1002-123-456789" },
			{ entityType: "BANK_ACCOUNT", text: "3333-01-1234567" },
		],
	},
	{
		id: "ko-contract-02",
		lang: "ko",
		domain: "contract",
		text: "대표자: 최영희, 사무실 (031) 789-4561, 070-4321-8765, 주소 경기 성남시 분당구 판교역로 235 에이치스퀘어 7층",
		gold: [
			{ entityType: "KR_PERSON", text: "최영희" },
			{ entityType: "KR_PHONE", text: "(031) 789-4561" },
			{ entityType: "KR_PHONE", text: "070-4321-8765" },
			{ entityType: "KR_ADDRESS", text: "경기 성남시 분당구 판교역로 235 에이치스퀘어 7층" },
		],
	},
	{
		id: "ko-chat-01",
		lang: "ko",
		domain: "chat",
		text: "김다은님 제 번호는 01098765432이에요! 카톡이나 daeun.kim@gmail.com으로 보내주세요. 신한 110-222-333444으로 35만원 입금해주시면 됩니다.",
		gold: [
			{ entityType: "KR_PERSON", text: "김다은" },
			{ entityType: "KR_PHONE", text: "01098765432" },
			{ entityType: "EMAIL", text: "daeun.kim@gmail.com" },
			{ entityType: "BANK_ACCOUNT", text: "110-222-333444" },
		],
	},
	{
		id: "ko-chat-02",
		lang: "ko",
		domain: "chat",
		text: "박서준 과장 법인카드 4111-1111-1111-1111로 결제했고, 정산은 3333-05-9876543 카카오뱅크로 부탁드립니다. 차량 123허4567 주차등록 완료.",
		gold: [
			{ entityType: "KR_PERSON", text: "박서준" },
			{ entityType: "CARD", text: "4111-1111-1111-1111" },
			{ entityType: "BANK_ACCOUNT", text: "3333-05-9876543" },
			{ entityType: "KR_VEHICLE", text: "123허4567" },
		],
	},
	{
		id: "ko-chat-03",
		lang: "ko",
		domain: "chat",
		text: "안녕하세요 저는 정수진입니다. 운전면허번호 11-22-123456-78 제출하고, 주민번호 9001011234568 확인 부탁드려요.",
		gold: [
			{ entityType: "KR_PERSON", text: "정수진" },
			{ entityType: "KR_DRIVER_LICENSE", text: "11-22-123456-78" },
			{ entityType: "KR_RRN", text: "9001011234568" },
		],
	},
	{
		id: "ko-id-01",
		lang: "ko",
		domain: "identity",
		text: "운전면허: 13-20-987654-12, 구여권 M98765432, 외국인등록번호 9001015234561, 차량번호 45가6789",
		gold: [
			{ entityType: "KR_DRIVER_LICENSE", text: "13-20-987654-12" },
			{ entityType: "KR_PASSPORT", text: "M98765432" },
			{ entityType: "KR_FRN", text: "9001015234561" },
			{ entityType: "KR_VEHICLE", text: "45가6789" },
		],
	},
	{
		id: "ko-med-01",
		lang: "ko",
		domain: "medical",
		text: "환자: 윤하늘, 건강보험증번호 1-2345678901, 보호자 연락처 +82-10-4444-5555, 부산 해운대구 센텀중앙로 97 1502호",
		gold: [
			{ entityType: "KR_PERSON", text: "윤하늘" },
			{ entityType: "KR_MEDICAL_INSURANCE", text: "1-2345678901" },
			{ entityType: "KR_PHONE", text: "+82-10-4444-5555" },
			{ entityType: "KR_ADDRESS", text: "부산 해운대구 센텀중앙로 97 1502호" },
		],
	},
	{
		id: "ko-legal-01",
		lang: "ko",
		domain: "legal",
		text: "원고: 강민호, 사건번호 2024가합12345, 대리인 김지훈 변호사, 연락처 02-530-1111, 이메일 legal@lawfirm.kr",
		gold: [
			{ entityType: "KR_PERSON", text: "강민호" },
			{ entityType: "KR_COURT_CASE", text: "2024가합12345" },
			{ entityType: "KR_PERSON", text: "김지훈" },
			{ entityType: "KR_PHONE", text: "02-530-1111" },
			{ entityType: "EMAIL", text: "legal@lawfirm.kr" },
		],
	},
	{
		id: "ko-obfuscated-01",
		lang: "ko",
		domain: "obfuscated",
		text: "전각전화 ０１０－１２３４－５６７８, 제로폭주민 9001\u200b01-1234568, 결합문자 9001\u030101-5234561",
		gold: [
			{ entityType: "KR_PHONE", text: "０１０－１２３４－５６７８" },
			{ entityType: "KR_RRN", text: "9001\u200b01-1234568" },
			{ entityType: "KR_FRN", text: "9001\u030101-5234561" },
		],
	},
	{
		id: "ko-finance-01",
		lang: "ko",
		domain: "finance",
		text: "국민은행 123401-04-123456, 토스뱅크 1000-1234-5678, 농협 302-1234-5678-91, BTC 지갑 bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4",
		gold: [
			{ entityType: "BANK_ACCOUNT", text: "123401-04-123456" },
			{ entityType: "BANK_ACCOUNT", text: "1000-1234-5678" },
			{ entityType: "BANK_ACCOUNT", text: "302-1234-5678-91" },
			{ entityType: "CRYPTO", text: "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4" },
		],
	},
	{
		id: "ko-neg-01",
		lang: "ko",
		domain: "hard-negative",
		text: "2026-12-27 릴리즈 v2.19.4 배포 완료. 주문번호 ORD-2026-1234567890, 가짜사업자 123-45-67890, 모델명 M123A4567, 코드 11-22-123456-78.",
		gold: [],
	},
	{
		id: "ko-neg-02",
		lang: "ko",
		domain: "hard-negative",
		text: "관계자님과 담당자님, 관리자님께 공유드립니다. 총 매출 12가3456원, 재고 123가4567건, Discord Guild 1512354544628011068, timestamp 1795440641320.",
		gold: [],
	},
	{
		id: "ko-neg-03",
		lang: "ko",
		domain: "hard-negative",
		text: "우리 회사는 국민 모두가 신뢰하는 하나 된 팀입니다. 신한류 콘텐츠 123-4567 조회수 달성, 2024년 12월 27일 회의록.",
		gold: [],
	},
	{
		id: "ko-neg-04",
		lang: "ko",
		domain: "hard-negative",
		text: "해시 0x71C7656EC7ab88b098defB751B7401B5f6d8976F, 시리얼 aa:bb:cc:dd:ee:ff, 법인 예시 130111-0006240, 팀장님 확인 부탁드립니다.",
		gold: [],
	},
];

const EN_DOCS: readonly BenchmarkDoc[] = [
	{
		id: "en-support-01",
		lang: "en",
		domain: "support",
		text: "Customer email alice.smith@acme.io called from (415) 555-2671 regarding shipment to 221 Baker Street, Apt 4.",
		gold: [
			{ entityType: "EMAIL", text: "alice.smith@acme.io" },
			{ entityType: "PHONE", text: "(415) 555-2671" },
			{ entityType: "ADDRESS", text: "221 Baker Street, Apt 4" },
		],
	},
	{
		id: "en-hr-01",
		lang: "en",
		domain: "hr",
		text: "Onboarding form: SSN 123-45-6789, ITIN 912-70-1234, US passport 123456789, UK NINO QQ 12 34 56 C, direct phone +1-212-555-0198.",
		gold: [
			{ entityType: "US_SSN", text: "123-45-6789" },
			{ entityType: "US_ITIN", text: "912-70-1234" },
			{ entityType: "US_PASSPORT", text: "123456789" },
			{ entityType: "UK_NINO", text: "QQ 12 34 56 C" },
			{ entityType: "PHONE", text: "+1-212-555-0198" },
		],
	},
	{
		id: "en-finance-01",
		lang: "en",
		domain: "finance",
		text: "Wire instructions: IBAN GB82 WEST 1234 5698 7654 32, backup IBAN DE89 3704 0044 0532 0130 00, ABA routing 021000021, account number: 9876543210.",
		gold: [
			{ entityType: "BANK_ACCOUNT", text: "GB82 WEST 1234 5698 7654 32" },
			{ entityType: "BANK_ACCOUNT", text: "DE89 3704 0044 0532 0130 00" },
			{ entityType: "US_BANK_ROUTING", text: "021000021" },
			{ entityType: "BANK_ACCOUNT", text: "account number: 9876543210" },
		],
	},
	{
		id: "en-finance-02",
		lang: "en",
		domain: "finance",
		text: "Charged Visa 4111-1111-1111-1111, backup Mastercard 5500 0000 0000 0004, Amex 3782 822463 10005. Invalid test card 4111-1111-1111-1112 ignored.",
		gold: [
			{ entityType: "CARD", text: "4111-1111-1111-1111" },
			{ entityType: "CARD", text: "5500 0000 0000 0004" },
			{ entityType: "CARD", text: "3782 822463 10005" },
		],
	},
	{
		id: "en-devops-01",
		lang: "en",
		domain: "devops",
		text: `Incident log: Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig, AWS key ${"AKIA"}${"ABCDEFGHIJKLMNOP"}, OpenAI sk-proj-abcdef1234567890abcdef1234567890, source IP 10.24.5.12, IPv6 2001:0db8:85a3:0000:0000:8a2e:0370:7334, MAC address aa:bb:cc:dd:ee:ff.`,
		gold: [
			{ entityType: "SECRET", text: "Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig" },
			{ entityType: "SECRET", text: `${"AKIA"}${"ABCDEFGHIJKLMNOP"}` },
			{ entityType: "SECRET", text: "sk-proj-abcdef1234567890abcdef1234567890" },
			{ entityType: "IP_ADDR", text: "10.24.5.12" },
			{ entityType: "IP_ADDR", text: "2001:0db8:85a3:0000:0000:8a2e:0370:7334" },
			{ entityType: "MAC_ADDRESS", text: "aa:bb:cc:dd:ee:ff" },
		],
	},
	{
		id: "en-crypto-01",
		lang: "en",
		domain: "crypto",
		text: "Treasury wallets: BTC P2PKH 1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa, SegWit bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4, Taproot bc1p5cyxnuxmeuwuvkwfem96lqzszd02n6xdcjrs20cac6yqjjwudpxqkedrcr, ETH wallet 0x71C7656EC7ab88b098defB751B7401B5f6d8976F.",
		gold: [
			{ entityType: "CRYPTO", text: "1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa" },
			{ entityType: "CRYPTO", text: "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4" },
			{ entityType: "CRYPTO", text: "bc1p5cyxnuxmeuwuvkwfem96lqzszd02n6xdcjrs20cac6yqjjwudpxqkedrcr" },
			{ entityType: "CRYPTO", text: "0x71C7656EC7ab88b098defB751B7401B5f6d8976F" },
		],
	},
	{
		id: "en-intl-01",
		lang: "en",
		domain: "international",
		text: "London office: +44 20 7946 0958, mail ops@london-office.co.uk, 742 Evergreen Terrace, Suite 12B, billing IBAN FR76 3000 6000 0112 3456 7890 189.",
		gold: [
			{ entityType: "PHONE", text: "+44 20 7946 0958" },
			{ entityType: "EMAIL", text: "ops@london-office.co.uk" },
			{ entityType: "ADDRESS", text: "742 Evergreen Terrace, Suite 12B" },
			{ entityType: "BANK_ACCOUNT", text: "FR76 3000 6000 0112 3456 7890 189" },
		],
	},
	{
		id: "en-obfuscated-01",
		lang: "en",
		domain: "obfuscated",
		text: "Fullwidth SSN １２３－４５－６７８９ and zero-width email alice\u200b@example.com",
		gold: [
			{ entityType: "US_SSN", text: "１２３－４５－６７８９" },
			{ entityType: "EMAIL", text: "alice\u200b@example.com" },
		],
	},
	{
		id: "en-neg-01",
		lang: "en",
		domain: "hard-negative",
		text: "Release v2.19.4 shipped on 2026-12-27. Revenue grew 23% (see pages 12-14). Build 123456789 passed with hash 0x71C7656EC7ab88b098defB751B7401B5f6d8976F.",
		gold: [],
	},
	{
		id: "en-neg-02",
		lang: "en",
		domain: "hard-negative",
		text: "Invalid SSN 000-45-6789 and 666-12-3456, bad IBAN GB82 WEST 1234 5698 7654 33, bad BTC 1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNb, bad ABA 021000022.",
		gold: [],
	},
	{
		id: "en-neg-03",
		lang: "en",
		domain: "hard-negative",
		text: "Discord snowflake 1512354544628011068, epoch ms 1795440641320, tracking 912-70-1234, serial aa:bb:cc:dd:ee:ff, code BG 12 34 56 C.",
		gold: [],
	},
];

function resolveGold(doc: BenchmarkDoc): ResolvedSpan[] {
	const resolved: ResolvedSpan[] = [];
	let cursor = 0;
	for (const span of doc.gold) {
		const idx = doc.text.indexOf(span.text, cursor);
		const start = idx >= 0 ? idx : doc.text.indexOf(span.text);
		if (start < 0) throw new Error(`Gold span not found in ${doc.id}: ${span.text}`);
		const end = start + span.text.length;
		cursor = end;
		resolved.push({ entityType: span.entityType, start, end, text: span.text });
	}
	return resolved;
}

function evaluateSuite(name: string, docs: readonly BenchmarkDoc[], languages: readonly PiiLanguage[]) {
	let tp = 0;
	let fp = 0;
	let fn = 0;
	let negFps = 0;
	let totalGold = 0;
	let leaked = 0;
	const perEntity = new Map<string, { tp: number; fp: number; fn: number }>();
	const misses: string[] = [];
	const extras: string[] = [];
	const latenciesMs: number[] = [];
	let totalChars = 0;

	const bump = (entity: string, field: "tp" | "fp" | "fn") => {
		const rec = perEntity.get(entity) ?? { tp: 0, fp: 0, fn: 0 };
		rec[field] += 1;
		perEntity.set(entity, rec);
	};

	for (const doc of docs) {
		const gold = resolveGold(doc);
		totalGold += gold.length;
		totalChars += doc.text.length;

		const t0 = performance.now();
		const preds = analyzePii(doc.text, { languages });
		const t1 = performance.now();
		latenciesMs.push(t1 - t0);

		const redacted = anonymizePii(doc.text, { languages }).text;
		for (const g of gold) {
			if (redacted.includes(g.text)) leaked += 1;
		}

		const matchedGold = new Set<number>();
		for (const p of preds) {
			const matchIdx = gold.findIndex(
				(g, idx) => !matchedGold.has(idx) && g.entityType === p.entityType && g.start === p.start && g.end === p.end,
			);
			if (matchIdx >= 0) {
				matchedGold.add(matchIdx);
				tp += 1;
				bump(p.entityType, "tp");
			} else {
				fp += 1;
				bump(p.entityType, "fp");
				if (doc.domain === "hard-negative") negFps += 1;
				extras.push(`${doc.id}: FP [${p.entityType}] ${JSON.stringify(doc.text.slice(p.start, p.end))}`);
			}
		}

		for (let i = 0; i < gold.length; i++) {
			if (!matchedGold.has(i)) {
				const g = gold[i]!;
				fn += 1;
				bump(g.entityType, "fn");
				misses.push(`${doc.id}: FN [${g.entityType}] ${JSON.stringify(g.text)}`);
			}
		}
	}

	const precision = tp + fp === 0 ? 1 : tp / (tp + fp);
	const recall = tp + fn === 0 ? 1 : tp / (tp + fn);
	const f1 = precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall);
	const leakRate = totalGold === 0 ? 0 : leaked / totalGold;

	const throughputIters = 100;
	const benchStart = performance.now();
	for (let i = 0; i < throughputIters; i++) {
		for (const doc of docs) analyzePii(doc.text, { languages });
	}
	const benchElapsedSec = (performance.now() - benchStart) / 1000;
	const docsPerSec = (docs.length * throughputIters) / benchElapsedSec;
	const mbPerSec = (totalChars * throughputIters) / (1024 * 1024) / benchElapsedSec;

	latenciesMs.sort((a, b) => a - b);
	const p50 = latenciesMs[Math.floor(latenciesMs.length * 0.5)] ?? 0;
	const p95 = latenciesMs[Math.floor(latenciesMs.length * 0.95)] ?? 0;

	return {
		name,
		docs: docs.length,
		totalGold,
		tp,
		fp,
		fn,
		negFps,
		precision,
		recall,
		f1,
		leakRate,
		p50,
		p95,
		docsPerSec,
		mbPerSec,
		perEntity: Object.fromEntries(
			[...perEntity.entries()].sort(([a], [b]) => a.localeCompare(b)),
		),
		misses,
		extras,
	};
}

const ko = evaluateSuite("Korean PII Suite", KO_DOCS, ["ko"]);
const en = evaluateSuite("English PII Suite", EN_DOCS, ["en"]);
const auto = evaluateSuite("Multilingual Auto Suite (KO+EN)", [...KO_DOCS, ...EN_DOCS], ["auto"]);

for (const r of [ko, en, auto]) {
	console.log(`\n=== ${r.name} ===`);
	console.log(
		`Docs=${r.docs} Gold=${r.totalGold} TP=${r.tp} FP=${r.fp} FN=${r.fn} HardNegFP=${r.negFps}`,
	);
	console.log(
		`Precision=${(r.precision * 100).toFixed(1)}% Recall=${(r.recall * 100).toFixed(1)}% F1=${(r.f1 * 100).toFixed(1)}% Leak=${(r.leakRate * 100).toFixed(1)}%`,
	);
	console.log(
		`Latency p50=${r.p50.toFixed(3)}ms p95=${r.p95.toFixed(3)}ms | Throughput=${r.docsPerSec.toFixed(0)} docs/s (${r.mbPerSec.toFixed(2)} MB/s)`,
	);
	if (r.misses.length > 0) console.log("Misses:\n  " + r.misses.join("\n  "));
	if (r.extras.length > 0) console.log("Extras:\n  " + r.extras.join("\n  "));
}
