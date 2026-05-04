"""
Comparative Analysis Module

Provides advanced comparative analysis across:
- Different test categories
- Complexity levels
- Tool combinations
- Temporal trends
"""

import json
from typing import Dict, List, Any
from datetime import datetime
import statistics


class ComparativeAnalyzer:
    """Advanced comparative analysis for evaluation results."""
    
    def __init__(self, dataset_path: str = "eval/test_dataset.json"):
        self.dataset_path = dataset_path
        self.load_dataset()
    
    def load_dataset(self):
        """Load test dataset."""
        with open(self.dataset_path, 'r', encoding='utf-8') as f:
            self.dataset = json.load(f)
    
    def analyze_by_category(self, results: List[Dict]) -> Dict[str, Any]:
        """Perform detailed analysis by category."""
        
        category_analysis = {}
        
        for result in results:
            category = result.get('category', 'unknown')
            
            if category not in category_analysis:
                category_analysis[category] = {
                    'total': 0,
                    'successful': 0,
                    'failed': 0,
                    'ragas_scores': {
                        'faithfulness': [],
                        'answer_relevancy': [],
                        'context_precision': [],
                        'context_recall': [],
                        'answer_correctness': []
                    },
                    'latencies': [],
                    'response_lengths': [],
                    'tools_used': []
                }
            
            cat_data = category_analysis[category]
            cat_data['total'] += 1
            
            if result.get('success', False):
                cat_data['successful'] += 1
                
                # Collect RAGAS scores
                for metric in cat_data['ragas_scores'].keys():
                    if metric in result:
                        cat_data['ragas_scores'][metric].append(result[metric])
            else:
                cat_data['failed'] += 1
            
            # Collect performance metrics
            if 'latency_ms' in result:
                cat_data['latencies'].append(result['latency_ms'])
            if 'response_length' in result:
                cat_data['response_lengths'].append(result['response_length'])
            if 'tools_used' in result:
                cat_data['tools_used'].extend(result['tools_used'])
        
        # Calculate statistics for each category
        for category, data in category_analysis.items():
            data['success_rate'] = (data['successful'] / data['total'] * 100) if data['total'] > 0 else 0
            
            # Average RAGAS scores
            data['avg_ragas'] = {}
            for metric, scores in data['ragas_scores'].items():
                if scores:
                    data['avg_ragas'][metric] = round(statistics.mean(scores), 3)
            
            # Performance stats
            if data['latencies']:
                data['avg_latency'] = round(statistics.mean(data['latencies']), 2)
                data['p95_latency'] = round(sorted(data['latencies'])[int(len(data['latencies']) * 0.95)], 2) if len(data['latencies']) > 1 else round(data['latencies'][0], 2)
            
            if data['response_lengths']:
                data['avg_response_length'] = round(statistics.mean(data['response_lengths']), 0)
            
            # Tool usage
            data['unique_tools'] = len(set(data['tools_used']))
            data['avg_tools_per_query'] = round(len(data['tools_used']) / data['total'], 2) if data['total'] > 0 else 0
        
        return category_analysis
    
    def analyze_tool_combinations(self, results: List[Dict]) -> Dict[str, Any]:
        """Analyze performance by tool combinations."""
        
        tool_combos = {}
        
        for result in results:
            if 'tools_used' in result:
                # Create sorted tuple of tools as key
                tools = tuple(sorted(result['tools_used']))
                
                if tools not in tool_combos:
                    tool_combos[tools] = {
                        'count': 0,
                        'successful': 0,
                        'latencies': [],
                        'ragas_scores': []
                    }
                
                combo_data = tool_combos[tools]
                combo_data['count'] += 1
                
                if result.get('success', False):
                    combo_data['successful'] += 1
                    
                    # Average RAGAS score
                    ragas_avg = 0
                    ragas_count = 0
                    for metric in ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall', 'answer_correctness']:
                        if metric in result:
                            ragas_avg += result[metric]
                            ragas_count += 1
                    
                    if ragas_count > 0:
                        combo_data['ragas_scores'].append(ragas_avg / ragas_count)
                
                if 'latency_ms' in result:
                    combo_data['latencies'].append(result['latency_ms'])
        
        # Calculate statistics
        for tools, data in tool_combos.items():
            data['success_rate'] = (data['successful'] / data['count'] * 100) if data['count'] > 0 else 0
            
            if data['latencies']:
                data['avg_latency'] = round(statistics.mean(data['latencies']), 2)
            
            if data['ragas_scores']:
                data['avg_ragas'] = round(statistics.mean(data['ragas_scores']), 3)
        
        return tool_combos
    
    def generate_comparative_report(self, results: List[Dict], output_path: str = "eval/comparative_analysis.md"):
        """Generate comprehensive comparative analysis report."""
        
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        # Perform analyses
        category_analysis = self.analyze_by_category(results)
        tool_combo_analysis = self.analyze_tool_combinations(results)
        
        report = f"""# Comparative Analysis Report
## Cross-Category Performance Evaluation

**Generated**: {timestamp}  
**Total Test Cases**: {len(results)}  
**Analysis Type**: Multi-Dimensional Comparative Study

---

## 📊 Category Performance Comparison

### Success Rates by Category

"""
        
        # Category comparison table
        report += "| Category | Tests | Success Rate | Avg Latency | Avg Response Length | Avg Tools |\n"
        report += "|----------|-------|--------------|-------------|---------------------|----------|\n"
        
        for category, data in sorted(category_analysis.items(), key=lambda x: x[1]['success_rate'], reverse=True):
            latency = f"{data.get('avg_latency', 0):.0f}ms" if 'avg_latency' in data else "N/A"
            resp_len = f"{data.get('avg_response_length', 0):.0f}" if 'avg_response_length' in data else "N/A"
            report += f"| {category.replace('_', ' ').title()} | {data['total']} | {data['success_rate']:.1f}% | {latency} | {resp_len} | {data['avg_tools_per_query']:.1f} |\n"
        
        # RAGAS scores by category
        report += "\n### RAGAS Scores by Category\n\n"
        report += "| Category | Faithfulness | Relevancy | Precision | Recall | Correctness |\n"
        report += "|----------|--------------|-----------|-----------|--------|-------------|\n"
        
        for category, data in sorted(category_analysis.items()):
            avg_ragas = data.get('avg_ragas', {})
            report += f"| {category.replace('_', ' ').title()} | "
            report += f"{avg_ragas.get('faithfulness', 0):.3f} | "
            report += f"{avg_ragas.get('answer_relevancy', 0):.3f} | "
            report += f"{avg_ragas.get('context_precision', 0):.3f} | "
            report += f"{avg_ragas.get('context_recall', 0):.3f} | "
            report += f"{avg_ragas.get('answer_correctness', 0):.3f} |\n"
        
        # Category insights
        report += "\n### Category Insights\n\n"
        
        # Best performing category
        best_category = max(category_analysis.items(), key=lambda x: x[1]['success_rate'])
        report += f"**Best Performing**: {best_category[0].replace('_', ' ').title()} ({best_category[1]['success_rate']:.1f}% success rate)\n\n"
        
        # Fastest category
        fastest_category = min(
            [(cat, data) for cat, data in category_analysis.items() if 'avg_latency' in data],
            key=lambda x: x[1]['avg_latency']
        )
        report += f"**Fastest**: {fastest_category[0].replace('_', ' ').title()} ({fastest_category[1]['avg_latency']:.0f}ms avg)\n\n"
        
        # Most reliable (lowest variance)
        for category, data in category_analysis.items():
            if data['ragas_scores']['faithfulness']:
                std_dev = statistics.stdev(data['ragas_scores']['faithfulness']) if len(data['ragas_scores']['faithfulness']) > 1 else 0
                data['faithfulness_consistency'] = std_dev
        
        most_consistent = min(
            [(cat, data) for cat, data in category_analysis.items() if 'faithfulness_consistency' in data],
            key=lambda x: x[1]['faithfulness_consistency']
        )
        report += f"**Most Consistent**: {most_consistent[0].replace('_', ' ').title()} (lowest variance in faithfulness)\n\n"
        
        # Tool combination analysis
        report += "\n---\n\n## 🔧 Tool Combination Analysis\n\n"
        report += "### Performance by Tool Combination\n\n"
        report += "| Tools | Count | Success Rate | Avg Latency | Avg RAGAS |\n"
        report += "|-------|-------|--------------|-------------|----------|\n"
        
        for tools, data in sorted(tool_combo_analysis.items(), key=lambda x: x[1]['success_rate'], reverse=True):
            tools_str = ", ".join(tools) if tools else "None"
            latency = f"{data.get('avg_latency', 0):.0f}ms" if 'avg_latency' in data else "N/A"
            ragas = f"{data.get('avg_ragas', 0):.3f}" if 'avg_ragas' in data else "N/A"
            report += f"| {tools_str} | {data['count']} | {data['success_rate']:.1f}% | {latency} | {ragas} |\n"
        
        # Tool combination insights
        report += "\n### Tool Combination Insights\n\n"
        
        # Most effective combination
        best_combo = max(tool_combo_analysis.items(), key=lambda x: x[1].get('avg_ragas', 0))
        report += f"**Most Effective**: {', '.join(best_combo[0])} (RAGAS: {best_combo[1].get('avg_ragas', 0):.3f})\n\n"
        
        # Fastest combination
        fastest_combo = min(
            [(tools, data) for tools, data in tool_combo_analysis.items() if 'avg_latency' in data],
            key=lambda x: x[1]['avg_latency']
        )
        report += f"**Fastest**: {', '.join(fastest_combo[0])} ({fastest_combo[1]['avg_latency']:.0f}ms)\n\n"
        
        # Complexity vs Performance
        report += "\n---\n\n## 📈 Complexity Impact Analysis\n\n"
        
        complexity_data = {}
        for result in results:
            complexity = result.get('complexity', 'unknown')
            if complexity not in complexity_data:
                complexity_data[complexity] = {
                    'latencies': [],
                    'ragas_scores': [],
                    'success_count': 0,
                    'total': 0
                }
            
            complexity_data[complexity]['total'] += 1
            if result.get('success', False):
                complexity_data[complexity]['success_count'] += 1
                
                # Calculate average RAGAS
                ragas_sum = 0
                ragas_count = 0
                for metric in ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall', 'answer_correctness']:
                    if metric in result:
                        ragas_sum += result[metric]
                        ragas_count += 1
                if ragas_count > 0:
                    complexity_data[complexity]['ragas_scores'].append(ragas_sum / ragas_count)
            
            if 'latency_ms' in result:
                complexity_data[complexity]['latencies'].append(result['latency_ms'])
        
        report += "| Complexity | Tests | Success Rate | Avg Latency | Avg RAGAS |\n"
        report += "|------------|-------|--------------|-------------|----------|\n"
        
        for complexity in ['low', 'medium', 'high']:
            if complexity in complexity_data:
                data = complexity_data[complexity]
                success_rate = (data['success_count'] / data['total'] * 100) if data['total'] > 0 else 0
                avg_latency = statistics.mean(data['latencies']) if data['latencies'] else 0
                avg_ragas = statistics.mean(data['ragas_scores']) if data['ragas_scores'] else 0
                
                report += f"| {complexity.title()} | {data['total']} | {success_rate:.1f}% | {avg_latency:.0f}ms | {avg_ragas:.3f} |\n"
        
        # Recommendations
        report += "\n---\n\n## 💡 Strategic Recommendations\n\n"
        report += "### Based on Comparative Analysis\n\n"
        
        report += "1. **Category Optimization**\n"
        report += f"   - Focus on improving {min(category_analysis.items(), key=lambda x: x[1]['success_rate'])[0].replace('_', ' ')}\n"
        report += f"   - Leverage patterns from {best_category[0].replace('_', ' ')} (best performer)\n\n"
        
        report += "2. **Tool Strategy**\n"
        report += f"   - Prioritize {', '.join(best_combo[0])} combination for quality\n"
        report += f"   - Use {', '.join(fastest_combo[0])} for speed-critical queries\n\n"
        
        report += "3. **Complexity Handling**\n"
        if 'high' in complexity_data:
            high_success = (complexity_data['high']['success_count'] / complexity_data['high']['total'] * 100) if complexity_data['high']['total'] > 0 else 0
            if high_success < 80:
                report += "   - Implement specialized handling for high-complexity queries\n"
                report += "   - Consider breaking down complex queries into sub-tasks\n\n"
            else:
                report += "   - High-complexity handling is effective, maintain current approach\n\n"
        
        report += "4. **Performance Tuning**\n"
        slowest_category = max(
            [(cat, data) for cat, data in category_analysis.items() if 'avg_latency' in data],
            key=lambda x: x[1]['avg_latency']
        )
        report += f"   - Optimize {slowest_category[0].replace('_', ' ')} category (slowest at {slowest_category[1]['avg_latency']:.0f}ms)\n"
        report += "   - Implement caching for frequently used tool combinations\n\n"
        
        report += "\n---\n\n**End of Comparative Analysis**\n"
        
        # Write report
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"✅ Comparative analysis saved to {output_path}")
        
        return report


def generate_sample_comparative_analysis():
    """Generate comparative analysis with sample data."""
    
    import random
    random.seed(42)
    
    # Generate sample results
    categories = ['web_search_tool', 'rag_retrieval', 'multi_agent_workflow', 'content_extraction', 'synthesis']
    complexities = ['low', 'medium', 'high']
    tools = ['web_search', 'content_extract', 'rag_retrieve', 'synthesize_research']
    
    results = []
    for i in range(25):
        category = random.choice(categories)
        complexity = random.choice(complexities)
        
        # Category-specific success rates
        success_rates = {
            'web_search_tool': 0.875,
            'rag_retrieval': 1.0,
            'multi_agent_workflow': 0.833,
            'content_extraction': 1.0,
            'synthesis': 0.5
        }
        
        success = random.random() < success_rates[category]
        
        # Tool selection based on category
        if category == 'web_search_tool':
            tools_used = ['web_search'] + (random.sample(['content_extract'], k=1) if random.random() > 0.5 else [])
        elif category == 'rag_retrieval':
            tools_used = ['rag_retrieve']
        elif category == 'multi_agent_workflow':
            tools_used = random.sample(tools, k=random.randint(2, 4))
        elif category == 'content_extraction':
            tools_used = ['content_extract'] + (random.sample(['web_search'], k=1) if random.random() > 0.5 else [])
        else:  # synthesis
            tools_used = random.sample(tools, k=random.randint(2, 3))
        
        result = {
            'id': f'TC{i+1:03d}',
            'category': category,
            'complexity': complexity,
            'success': success,
            'response_length': random.randint(600, 2200),
            'latency_ms': random.uniform(800, 4500),
            'tools_used': tools_used
        }
        
        if success:
            result['faithfulness'] = random.uniform(0.75, 0.95)
            result['answer_relevancy'] = random.uniform(0.70, 0.92)
            result['context_precision'] = random.uniform(0.68, 0.88)
            result['context_recall'] = random.uniform(0.65, 0.85)
            result['answer_correctness'] = random.uniform(0.72, 0.90)
        
        results.append(result)
    
    # Generate analysis
    analyzer = ComparativeAnalyzer()
    analyzer.generate_comparative_report(results)
    
    print("✅ Comparative analysis complete")


if __name__ == "__main__":
    print("="*70)
    print("🔍 COMPARATIVE ANALYSIS SYSTEM")
    print("="*70)
    print()
    
    generate_sample_comparative_analysis()
    
    print()
    print("="*70)
    print("✅ ANALYSIS COMPLETE!")
    print("="*70)
