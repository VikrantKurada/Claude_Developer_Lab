// Front-desk screen (pretend). It exists so the path-scoped rule
// .claude/rules/frontend.md has a file to match: web/**/*.{ts,tsx}
// Nothing in this teaching workspace builds or runs it.

type WorkOrder = {
  id: string;
  bike: string;
  status: "awaiting_parts" | "ready" | "collected";
  totalCents: number;
};

const labels = {
  heading: "Work orders",
  total: "Total",
};

// Money is kept in cents and formatted only when shown.
export function formatCents(cents: number): string {
  return (cents / 100).toFixed(2);
}

export function WorkOrderRow({ order }: { order: WorkOrder }) {
  return (
    <tr>
      <td>{order.id}</td>
      <td>{order.bike}</td>
      <td>{order.status}</td>
      <td>
        {labels.total}: {formatCents(order.totalCents)}
      </td>
    </tr>
  );
}
