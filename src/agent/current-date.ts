const pad = (value: number): string => String(value).padStart(2, "0");

export function currentDateAddendum(now: Date = new Date()): string {
	const weekday = new Intl.DateTimeFormat("en-US", { weekday: "long" }).format(now);
	const offsetMinutes = -now.getTimezoneOffset();
	const sign = offsetMinutes < 0 ? "-" : "+";
	const absolute = Math.abs(offsetMinutes);
	const offset = `UTC${sign}${pad(Math.floor(absolute / 60))}:${pad(absolute % 60)}`;
	const zone = Intl.DateTimeFormat().resolvedOptions().timeZone;
	const date = `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`;
	return `\n\n<current_date>\nToday's date: ${date} (${weekday}), ${zone} (${offset}). The time of day is not part of these instructions; check the system clock (e.g., via \`bash\` \`date\`) when a question depends on it.\nResolve every relative date the user gives ("today", "last month", "this year", "by Friday") and every judgment of recency or whether a date has passed against this date.\n</current_date>`;
}
