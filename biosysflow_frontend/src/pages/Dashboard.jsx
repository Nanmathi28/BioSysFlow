import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  LineChart, Line, AreaChart, Area, BarChart, Bar,
  PieChart, Pie, Cell, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend
} from 'recharts';
import { Package, DollarSign, TrendingUp, Activity, AlertTriangle, Clock, ShoppingCart, Zap, Pill, Boxes, Target, AlertCircle, Calendar, RefreshCw, Brain, ArrowRight } from 'lucide-react';
import { KPICard, SectionCard, Badge } from '../components/ui';
import { lossCategoryColor } from '../utils/uiHelpers';
import { api, getForecastSummary } from '../services/api';

function fmt(v) {
  if (!v && v !== 0) return '—';
  if (v >= 100000) return `₹${(v / 100000).toFixed(1)}L`;
  if (v >= 1000) return `₹${(v / 1000).toFixed(0)}K`;
  return `₹${v}`;
}

export default function Dashboard() {
  const [summary, setSummary] = useState(null);
  const [analytics, setAnalytics] = useState(null);
  const [restock, setRestock] = useState(null);
  const [alerts, setAlerts] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [orders, setOrders] = useState([]);
  const [forecastSummary, setForecastSummary] = useState(null);
  const lossByCategory = analytics?.loss_by_category || [];
  useEffect(() => {
    const fetchDashboardData = () => {
      Promise.all([
        api.get('/dashboard/summary'),
        api.get('/analytics'),
        api.get('/restocking/recommendations'),
        api.get('/alerts'),
        api.get("/orders/admin"),
        getForecastSummary().catch(() => null),
      ])
        .then(([summaryData, analyticsData, restockData, alertsData, ordersData, fcSummaryData]) => {
          setSummary(summaryData);
          setAnalytics(analyticsData);
          setRestock(restockData);
          setAlerts(alertsData.slice(0, 5));
          setOrders(ordersData.orders || []);
          setForecastSummary(fcSummaryData);
        })
        .catch(err => {
          console.error('Dashboard error:', err);
          setError(err.message || 'Could not load dashboard data');
        })
        .finally(() => setLoading(false));
    };
    fetchDashboardData();

    // Auto-refresh dashboard every 30 seconds
    const interval = setInterval(fetchDashboardData, 30000);

    return () => clearInterval(interval);
  }, []);

  const pendingOrders = orders.filter(
    order => order.status === "pending"
  );

  const recentOrders = [...orders]
    .sort((a, b) => new Date(b.created_at) - new Date(a.created_at))
    .slice(0, 5);

  const kpis = [
    { icon: <Pill size={20} />, label: 'Total Medicines', value: summary ? summary.total_medicines.toString() : '0', sub: 'Total registered', trend: '', color: 'blue', delay: 0 },
    { icon: <DollarSign size={20} />, label: 'Inventory Items', value: summary ? summary.total_inventory_items.toString() : '0', sub: 'Active inventory rows', trend: '', color: 'cyan', delay: 0.05 },
    { icon: <TrendingUp size={20} />, label: 'Low Stock Items', value: summary ? summary.low_stock_items.toString() : '0', sub: 'Reorder soon', trend: '', color: 'amber', delay: 0.1 },
    { icon: <AlertCircle size={20} />, label: 'Critical Medicines', value: summary ? summary.critical_stock_items.toString() : '0', sub: 'Immediate action', trend: '', color: 'red', delay: 0.15 },
    { icon: <Calendar size={20} />, label: 'Near Expiry', value: summary ? summary.near_expiry_items.toString() : '0', sub: 'Within 30 days', trend: '', color: 'amber', delay: 0.2 },
    { icon: <Boxes size={20} />, label: 'Suppliers', value: summary ? summary.total_suppliers.toString() : '0', sub: 'Active suppliers', color: 'purple', delay: 0.25 },
  ];

  const alertColors = { critical: 'red', low: 'amber', expiry: 'amber', forecast: 'blue', restock: 'green' };

  const topForecastItems = [...(forecastSummary?.items || [])]
    .sort((a, b) => {
      const av = a.predicted_qty ?? -1;
      const bv = b.predicted_qty ?? -1;
      return bv - av;
    })
    .slice(0, 5);

  // Use analytics data or empty arrays
  const salesData = (analytics?.monthly_trends || [])
    .filter(t => Number.isFinite(Number(t.value)))
    .map(t => ({
      month: t.month,
      sales: Number(t.value) > 0 ? Number(t.value) : null,
      forecast: null
    }));
  const inventoryHealth = analytics?.stock_status_distribution || [];
  const categoryDemand = analytics?.category_distribution || [];
  const expiryData = analytics?.expiry_risk_distribution || [];

  const restockItems = restock?.recommendations?.slice(0, 5).map(r => ({
    medicine: r.medicine_name,
    stock: r.current_stock,
    suggested: r.recommended_reorder_qty,
    priority: r.priority_level === 'critical' ? 'red' : r.priority_level === 'high' ? 'amber' : 'green'
  })) || [];

  if (loading) {
    return (
      <div className="flex items-center justify-center h-96">
        <div className="text-gray-500 dark:text-gray-400">Loading dashboard...</div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex items-center justify-center h-96">
        <div className="text-red-500 dark:text-red-400">Error: {error}</div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-gray-800 dark:text-white">Dashboard</h1>
        <p className="text-sm text-gray-500 dark:text-gray-400 mt-0.5">
          {new Date().toLocaleDateString("en-IN", {
            day: "numeric",
            month: "long",
            year: "numeric",
          })}
        </p>
      </div>

      {/* KPIs */}
      <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-6 gap-3">
        {kpis.map((k, i) => (
          <KPICard key={i} icon={k.icon} label={k.label} value={k.value} sub={k.sub} trend={k.trend} color={k.color} delay={k.delay} />
        ))}
      </div>

      {/* Charts row 1 */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Sales Trend */}
        <SectionCard title="Monthly Dispensing Trend">
          {salesData.length === 0 ? (
            <div className="flex items-center justify-center h-[260px] text-sm text-gray-500 dark:text-gray-400">
              No monthly dispensing history recorded yet.
            </div>
          ) : (
            <ResponsiveContainer width="100%" height={260}>
              <AreaChart data={salesData} margin={{ top: 5, right: 5, bottom: 0, left: 0 }}>
                <defs>
                  <linearGradient id="gArea" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#8b5cf6" stopOpacity={0.25} />
                    <stop offset="95%" stopColor="#8b5cf6" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
                <XAxis dataKey="month" tick={{ fontSize: 11, fill: '#9ca3af' }} tickLine={false} />
                <YAxis tickFormatter={v => `${v} u`} tick={{ fontSize: 10, fill: '#9ca3af' }} tickLine={false} axisLine={false} />
                <Tooltip formatter={v => (v !== null && v !== undefined ? `${Number(v).toLocaleString('en-IN')} units` : '—')} />
                <Area type="monotone" dataKey="forecast" stroke="#8b5cf6" strokeWidth={2} fill="url(#gArea)" name="Forecast" connectNulls dot={{ r: 3, fill: '#8b5cf6' }} />
                <Line type="monotone" dataKey="sales" stroke="#3b82f6" strokeWidth={2} dot={{ r: 3, fill: '#3b82f6' }} name="Dispensed Units" connectNulls={false} />
              </AreaChart>
            </ResponsiveContainer>
          )}
        </SectionCard>

        {/* Inventory Health Donut */}
        <SectionCard title="Inventory Health">
          <ResponsiveContainer width="100%" height={260}>
            <PieChart>
              <Pie data={inventoryHealth} cx="50%" cy="50%" innerRadius={80} outerRadius={120} paddingAngle={2} dataKey="value">
                {inventoryHealth.map((e, i) => (
                  <Cell key={i} fill={e.color || '#6b7280'} />
                ))}
              </Pie>
              <Tooltip formatter={(v, n) => [v, n]} />
            </PieChart>
          </ResponsiveContainer>
          <div className="space-y-1.5 mt-1">
            {inventoryHealth.map((item, i) => (
              <div key={i} className="flex items-center justify-between text-xs">
                <span className="flex items-center gap-1.5 text-gray-500 dark:text-gray-400">
                  <span className="w-2.5 h-2.5 rounded-sm" style={{ background: item.color || '#6b7280' }} />
                  {item.name}
                </span>
                <span className="font-semibold text-gray-700 dark:text-gray-300">{item.value}</span>
              </div>
            ))}
          </div>
        </SectionCard>
      </div>

      {/* Charts row 2 */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Category demand */}
        <SectionCard title="Potential Loss by Category">
          {lossByCategory.length === 0 ? (
            <div className="text-center py-12 text-gray-500 dark:text-gray-400">
              No expiry data available.
            </div>
          ) : (
            <ResponsiveContainer width="100%" height={220}>
              <BarChart
                data={lossByCategory}
                margin={{ top: 10, right: 20, left: 20, bottom: 30 }}
              >
                <CartesianGrid strokeDasharray="3 3" />

                <XAxis
                  dataKey="category"
                  angle={-20}
                  textAnchor="end"
                  interval={0}
                  tick={{ fontSize: 11 }}
                />

                <YAxis
                  tickFormatter={(v) => `₹${(v / 1000).toFixed(0)}k`}
                />

                <Tooltip
                  formatter={(value) => [
                    `₹${Number(value).toLocaleString()}`,
                    "Potential Loss"
                  ]}
                />

                <Bar dataKey="loss" radius={[4, 4, 0, 0]}>
                  {lossByCategory.map((entry, index) => (
                    <Cell
                      key={index}
                      fill={lossCategoryColor(entry.category, index)}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          )}
        </SectionCard>

        {/* Expiry Risk */}
        <SectionCard title="Expiry Risk Distribution">
          <ResponsiveContainer width="100%" height={180}>
            <BarChart data={expiryData} margin={{ top: 0, right: 5, bottom: 0, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" vertical={false} />
              <XAxis dataKey="range" tick={{ fontSize: 11, fill: '#9ca3af' }} tickLine={false} />
              <YAxis tick={{ fontSize: 10, fill: '#9ca3af' }} tickLine={false} axisLine={false} />
              <Tooltip />
              <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                {expiryData.map((e, i) => <Cell key={i} fill={e.color} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <div className="flex flex-wrap gap-3 mt-2 text-xs text-gray-400">
            {expiryData.map((e, i) => (
              <span key={i} className="flex items-center gap-1"><span className="w-2 h-2 rounded-full" style={{ background: e.color }} />{e.range}</span>
            ))}
          </div>
        </SectionCard>
      </div>

      {/* Bottom panels */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* TSB Demand Forecast Overview */}
        <SectionCard
          title={<div className="flex items-center gap-2"><Brain size={18} className="text-blue-500" /> TSB Demand Forecast Overview</div>}
          action={
            <Link to="/forecast" className="text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline flex items-center gap-1">
              Details <ArrowRight size={12} />
            </Link>
          }
          className="lg:col-span-1"
        >
          {!forecastSummary || !forecastSummary.latest_run ? (
            <div className="space-y-3 py-2 text-xs text-gray-500 dark:text-gray-400">
              <p>No weekly TSB forecast run has been executed yet (`INR` live ledger).</p>
              <Link to="/forecast" className="btn-secondary inline-flex text-xs">
                Open Forecast Workspace
              </Link>
            </div>
          ) : (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-gray-500 dark:text-gray-400">
                <span>Origin week: <strong className="text-gray-700 dark:text-gray-200">{forecastSummary.latest_run.forecast_origin_week_start}</strong></span>
                <Badge variant="blue">TSB α=0.20, β=0.20</Badge>
              </div>
              <div className="grid grid-cols-3 gap-2 text-center text-xs">
                <div className="p-2 rounded-lg bg-green-50 dark:bg-green-900/20">
                  <p className="font-bold text-green-700 dark:text-green-400">{forecastSummary.breakdown?.tsb_primary_count ?? 0}</p>
                  <p className="text-[11px] text-gray-500">Primary TSB</p>
                </div>
                <div className="p-2 rounded-lg bg-blue-50 dark:bg-blue-900/20">
                  <p className="font-bold text-blue-700 dark:text-blue-400">{forecastSummary.breakdown?.fallback_count ?? 0}</p>
                  <p className="text-[11px] text-gray-500">Fallback</p>
                </div>
                <div className="p-2 rounded-lg bg-gray-50 dark:bg-gray-700/50">
                  <p className="font-bold text-gray-700 dark:text-gray-300">{forecastSummary.breakdown?.insufficient_history_count ?? 0}</p>
                  <p className="text-[11px] text-gray-500">No History</p>
                </div>
              </div>
              <div className="space-y-1.5 pt-1">
                {topForecastItems.map(item => (
                  <div key={item.medicine_id} className="flex items-center justify-between text-xs py-1 border-b border-gray-100 dark:border-gray-700/60 last:border-0">
                    <span className="font-medium text-gray-700 dark:text-gray-200 truncate pr-2">{item.medicine_name}</span>
                    <span className="font-semibold text-blue-600 dark:text-blue-400 whitespace-nowrap">
                      {item.predicted_qty === null || item.predicted_qty === undefined
                        ? 'Insufficient History (N/A)'
                        : `${Number(item.predicted_qty).toFixed(1)} u/wk`}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </SectionCard>

        {/* Alerts */}
        <SectionCard title="Pending Patient Requests">

          <div className="space-y-2">

            {pendingOrders.length === 0 ? (

              <p className="text-sm text-gray-400 text-center py-6">
                No pending patient requests.
              </p>

            ) : (

              pendingOrders.map(order => (

                <div
                  key={order.id}
                  className="flex items-center justify-between py-2 border-b last:border-0"
                >

                  <div>
                    <p className="text-sm font-medium">
                      {order.order_number}
                    </p>

                    <p className="text-xs text-gray-500">
                      {order.user_name}
                    </p>

                  </div>

                  <Badge variant="amber">
                    Pending
                  </Badge>

                </div>

              ))

            )}

          </div>

        </SectionCard>

        {/* Restock suggestions */}
        <SectionCard title="Recent Orders">

          <div className="space-y-2">

            {recentOrders.map(order => (

              <div
                key={order.id}
                className="flex items-center justify-between py-2 border-b last:border-0"
              >

                <div>

                  <p className="text-sm font-medium">
                    {order.order_number}
                  </p>

                  <p className="text-xs text-gray-500">
                    {order.user_name}
                  </p>

                </div>

                <Badge
                  variant={
                    order.status === "confirmed"
                      ? "green"
                      : order.status === "cancelled"
                        ? "red"
                        : "amber"
                  }
                >
                  {order.status}
                </Badge>

              </div>

            ))}

          </div>

        </SectionCard>
      </div>
    </div>
  );
}
