import { type Component, Container } from "@earendil-works/pi-tui";

function childrenOf(component: Component): readonly Component[] | undefined {
	return component instanceof Container && component.render === Container.prototype.render
		? component.children
		: undefined;
}

export function rowBelow(root: Pick<Container, "children">, target: Component, width: number): string | undefined {
	let passed = false;
	const search = (components: readonly Component[]): string | undefined => {
		for (const component of components) {
			if (component === target) {
				passed = true;
				continue;
			}
			const children = childrenOf(component);
			const row = children !== undefined ? search(children) : passed ? component.render(width)[0] : undefined;
			if (row !== undefined) return row;
		}
		return undefined;
	};
	return search(root.children);
}
