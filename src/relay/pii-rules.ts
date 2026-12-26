import {
	BUILTIN_PII_RECOGNIZERS,
	isPaymentCardNumber,
	luhnValid,
	type PiiLanguage,
	type PiiRuleScope,
} from "../privacy/pii/index.ts";

export { isPaymentCardNumber, luhnValid, type PiiLanguage, type PiiRuleScope };

export interface PiiRule {
	readonly label: string;
	readonly scope: PiiRuleScope;
	readonly pattern: RegExp;
	readonly validate?: (match: string) => boolean;
}

export const PII_RULES: readonly PiiRule[] = BUILTIN_PII_RECOGNIZERS.flatMap((recognizer) =>
	recognizer.patterns.map((pattern) => {
		const validate = recognizer.validate;
		return {
			label: recognizer.entityType,
			scope: recognizer.scope,
			pattern: pattern.regex,
			...(validate === undefined ? {} : { validate: (match: string) => validate(match) !== false }),
		};
	}),
);
