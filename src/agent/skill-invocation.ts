export interface SkillInvocation {
	readonly name: string;
	readonly location: string;
	readonly content: string;
}

export function formatSkillInvocation(skill: SkillInvocation): string {
	return `<skill name="${skill.name}" location="${skill.location}">\n${skill.content}\n</skill>`;
}
