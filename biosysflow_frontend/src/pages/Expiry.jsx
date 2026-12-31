import { useState, useEffect } from 'react';
import { motion } from 'framer-motion';
import { PieChart, Pie, Cell, Tooltip, ResponsiveContainer, BarChart, Bar, XAxis, YAxis, CartesianGrid } from 'recharts';
import { AlertCircle, AlertTriangle, Skull, DollarSign, Calendar } from 'lucide-react';
import { SectionCard, KPICard, Badge } from '../components/ui';
import { lossCategoryColor } from '../utils/uiHelpers';
import { api } from '../services/api';

export default function Expiry() {
  const [criticalMedicines, setCriticalMedicines] = useState([]);
  const [warningMedicines, setWarningMedicines] = useState([]);
  const [safeMedicines, setSafeMedicines] = useState([]);
  const [datasetSnapshots, setDatasetSnapshots] = useState([]);
  const [analytics, setAnalytics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    Promise.all([
      api.get('/expiry/critical'),
      api.get('/expiry/warning'),
      api.get('/expiry/safe'),
      api.get('/analytics'),
      api.get('/expiry/dataset-snapshots')
    ])
      .then(([criticalData, warningData, safeData, analyticsData, snapshotData]) => {
        setCriticalMedicines(criticalData);
        setWarningMedicines(warningData);
        setSafeMedicines(safeData);
        setAnalytics(analyticsData);
        setDatasetSnapshots(snapshotData);
      })
      .catch(err => setError(err.message || 'Could not load expiry data'))
      .finally(() => setLoading(false));
  }, []);
  

  // Calculate days to expiry
  const calculateDaysLeft = (expiryDate) => {
    const now = new Date();
    const expiry = new Date(expiryDate);
    const diffTime = expiry - now;
    const diffDays = Math.ceil(diffTime / (1000 * 60 * 60 * 24));
    return diffDays;
  };

  // Combine all medicines with expiry info
  const allExpiryItems = [
    ...criticalMedicines.map(m => ({ ...m, risk: 'high' })),
    ...warningMedicines.map(m => ({ ...m, risk: 'medium' })),
    ...safeMedicines.slice(0, 10).map(m => ({ ...m, risk: 'low' }))
  ].map(m => ({
    medicine: m.medicine_name,
    batch: m.batch_number,
    expiry: new Date(m.expiry_date).toLocaleDateString(),
    daysLeft: calculateDaysLeft(m.expiry_date),
    risk: m.risk,
    stock: 0 // Would need inventory data
  }));

  // Use analytics data for expiry distribution
  const expiryData = analytics?.expiry_risk_distribution || [];

  const lossByCategory = analytics?.loss_by_category || [];

  // Calculate KPIs
  const criticalCount = criticalMedicines.length;
  const warningCount = warningMedicines.length;
  const expiredCount = allExpiryItems.filter(e => e.daysLeft < 0).length;
  const potentialLoss = (lossByCategory || []).reduce((sum, entry) => sum + Number(entry.loss || 0), 0);

  if (loading) {
    return (
      <div className="flex items-center justify-center h-96">
        <div className="text-gray-500 dark:text-gray-400">Loading expiry data...</div>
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
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-bold text-gray-800 dark:text-white">Expiry Management</h1>
        <p className="text-sm text-gray-500 mt-0.5">Reduce wastage and protect inventory value</p>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <KPICard icon={<AlertCircle size={20} />} label="Expiring in 30 days" value={criticalCount} sub="High risk" color="red" delay={0} />
        <KPICard icon={<AlertTriangle size={20} />} label="Expiring in 90 days" value={warningCount} sub="Medium risk" color="amber" delay={0.05} />
        <KPICard icon={<Skull size={20} />} label="Expired Medicines" value={expiredCount} sub="Dispose immediately" color="red" delay={0.1} />
        <KPICard icon={<DollarSign size={20} />} label="Potential Loss" value={`₹${potentialLoss.toLocaleString()}`} sub="Operational stock only" color="amber" delay={0.15} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <SectionCard title="Expiry Risk Distribution">
          <ResponsiveContainer width="100%" height={200}>
            <PieChart>
              <Pie data={expiryData} cx="50%" cy="50%" outerRadius={80} innerRadius={50} paddingAngle={2} dataKey="count">
                {expiryData.map((e, i) => <Cell key={i} fill={e.color} />)}
              </Pie>
              <Tooltip formatter={(v, _, props) => [v + ' medicines', props.payload.range]} />
            </PieChart>
          </ResponsiveContainer>
          <div className="flex flex-wrap gap-3 mt-2 text-xs">
            {expiryData.map((e, i) => (
              <span key={i} className="flex items-center gap-1.5 text-gray-500 dark:text-gray-400">
                <span className="w-2.5 h-2.5 rounded-full" style={{ background: e.color }} />
                {e.range} ({e.count})
              </span>
            ))}
          </div>
        </SectionCard>

        <SectionCard title="Potential Loss by Category">
          {lossByCategory.length === 0 ? (
            <div className="text-center py-12 text-gray-500 dark:text-gray-400">
              No expiry data available.
            </div>
          ) : (
            <ResponsiveContainer width="100%" height={250}>
              <BarChart
                data={lossByCategory}
                margin={{
                  top: 15,
                  right: 20,
                  left: 45,
                  bottom: 55,
                }}
              >
                <CartesianGrid
                  strokeDasharray="3 3"
                  vertical={false}
                />

                <XAxis
                  dataKey="category"
                  interval={0}
                  angle={-20}
                  textAnchor="end"
                  height={70}
                  tick={{
                    fontSize: 11,
                    fill: "#6b7280",
                  }}
                />

                <YAxis
                  tick={{
                    fontSize: 11,
                    fill: "#6b7280",
                  }}
                  tickFormatter={(value) => {
                    if (value >= 100000)
                      return `₹${(value / 100000).toFixed(1)}L`;
                    if (value >= 1000)
                      return `₹${(value / 1000).toFixed(0)}K`;
                    return `₹${value}`;
                  }}
                />

                <Tooltip
                  formatter={(value) => [
                    `₹${Number(value).toLocaleString("en-IN")}`,
                    "Potential Loss",
                  ]}
                />

                <Bar
                  dataKey="loss"
                  radius={[6, 6, 0, 0]}
                >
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
      </div>

      <SectionCard title="Near-Expiry Medicines">
        {allExpiryItems.length === 0 ? (
          <div className="text-center py-12 text-gray-500 dark:text-gray-400">
            No medicines near expiry. All medicines are within safe expiry dates.
          </div>
        ) : (
          <div className="overflow-x-auto -mx-5">
            <table className="w-full min-w-[550px]">
              <thead className="border-b border-gray-100 dark:border-gray-700">
                <tr>
                  <th className="table-th">Medicine</th>
                  <th className="table-th">Batch Number</th>
                  <th className="table-th">Expiry Date</th>
                  <th className="table-th">Days Left</th>
                  <th className="table-th">Risk Level</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-50 dark:divide-gray-700/40">
                {allExpiryItems.slice(0, 10).map((e, i) => (
                  <motion.tr key={i} initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: i * 0.05 }} className="hover:bg-gray-50/70 dark:hover:bg-gray-700/20">
                    <td className="table-td font-semibold text-gray-800 dark:text-gray-100">{e.medicine}</td>
                    <td className="table-td text-xs font-mono text-gray-400">{e.batch}</td>
                    <td className="table-td text-gray-500 dark:text-gray-400">{e.expiry}</td>
                    <td className="table-td">
                      <span className={`font-bold text-sm ${e.daysLeft <= 21 ? 'text-red-600' : e.daysLeft <= 60 ? 'text-amber-600' : 'text-green-600'}`}>
                        {e.daysLeft}
                      </span>
                    </td>
                    <td className="table-td"><Badge variant={{ high: 'high', medium: 'medium', low: 'healthy' }[e.risk] || 'gray'}>{e.risk.charAt(0).toUpperCase() + e.risk.slice(1)} Risk</Badge></td>
                  </motion.tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </SectionCard>

      <SectionCard title="Historical Dataset Expiry Observations">
        <p className="mb-3 text-xs text-amber-700 dark:text-amber-300">Expiry intervals below are measured from each CSV observation date. They are historical records, not current expiry alerts or disposal instructions.</p>
        {datasetSnapshots.length === 0 ? (
          <div className="py-8 text-center text-sm text-gray-500">No historical expiry observations available.</div>
        ) : (
          <div className="overflow-x-auto max-h-80">
            <table className="w-full min-w-[600px]">
              <thead className="sticky top-0 bg-white dark:bg-gray-800 border-b border-gray-100 dark:border-gray-700"><tr><th className="table-th">Medicine</th><th className="table-th">Batch</th><th className="table-th">Expiry date</th><th className="table-th">Observed as of</th><th className="table-th">Days to expiry then</th></tr></thead>
              <tbody className="divide-y divide-gray-50 dark:divide-gray-700/40">{datasetSnapshots.map(item => <tr key={item.id}><td className="table-td font-semibold">{item.medicine_name}</td><td className="table-td">{item.batch_number || '—'}</td><td className="table-td">{item.expiry_date ? new Date(item.expiry_date).toLocaleDateString() : '—'}</td><td className="table-td">{item.observed_on ? new Date(`${item.observed_on}T00:00:00`).toLocaleDateString() : '—'}</td><td className="table-td">{item.days_to_expiry_at_observation ?? '—'}</td></tr>)}</tbody>
            </table>
          </div>
        )}
      </SectionCard>
    </div>
  );
}
