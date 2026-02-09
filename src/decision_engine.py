"""
Decision Engine for Fraud Detection

This module implements the business logic for making automated decisions
based on fraud prediction scores.
"""

from enum import Enum
from typing import Dict, List, Optional
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RiskLevel(Enum):
    """Risk level classification."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class Decision(Enum):
    """Automated decision types."""
    APPROVE = "APPROVE"
    REVIEW = "REVIEW"
    REJECT = "REJECT"


@dataclass
class DecisionThresholds:
    """
    Configurable thresholds for decision making.
    
    Attributes:
        low_risk: Threshold below which transaction is low risk (approve)
        medium_risk: Threshold below which transaction is medium risk (review)
        high_risk: Threshold above which transaction is high risk (reject)
    """
    low_risk: float = 0.3
    medium_risk: float = 0.7
    high_risk: float = 0.7  # Same as medium for now
    critical_risk: float = 0.9
    
    def __post_init__(self):
        """Validate thresholds."""
        if not (0 <= self.low_risk <= self.medium_risk <= self.high_risk <= 1):
            raise ValueError("Thresholds must be in ascending order between 0 and 1")


class DecisionEngine:
    """
    Business logic engine for automated fraud decisions.
    
    This engine takes fraud probability scores and applies business rules
    to make automated decisions (APPROVE, REVIEW, REJECT).
    """
    
    def __init__(self, thresholds: Optional[DecisionThresholds] = None):
        """
        Initialize the decision engine.
        
        Args:
            thresholds (DecisionThresholds, optional): Custom decision thresholds.
        """
        self.thresholds = thresholds or DecisionThresholds()
        logger.info(f"Decision Engine initialized with thresholds: "
                   f"LOW={self.thresholds.low_risk}, "
                   f"MEDIUM={self.thresholds.medium_risk}, "
                   f"HIGH={self.thresholds.high_risk}")
    
    def classify_risk(self, fraud_probability: float) -> RiskLevel:
        """
        Classify transaction risk level based on fraud probability.
        
        Args:
            fraud_probability (float): Fraud probability score (0-1).
            
        Returns:
            RiskLevel: Risk classification.
        """
        if fraud_probability >= self.thresholds.critical_risk:
            return RiskLevel.CRITICAL
        elif fraud_probability >= self.thresholds.high_risk:
            return RiskLevel.HIGH
        elif fraud_probability >= self.thresholds.low_risk:
            return RiskLevel.MEDIUM
        else:
            return RiskLevel.LOW
    
    def make_decision(self, fraud_probability: float, 
                     transaction_amount: Optional[float] = None,
                     additional_rules: Optional[Dict] = None) -> Decision:
        """
        Make automated decision based on fraud probability and business rules.
        
        Args:
            fraud_probability (float): Fraud probability score (0-1).
            transaction_amount (float, optional): Transaction amount for additional rules.
            additional_rules (Dict, optional): Additional business rules to apply.
            
        Returns:
            Decision: Automated decision (APPROVE, REVIEW, REJECT).
        """
        risk_level = self.classify_risk(fraud_probability)
        
        # Base decision logic
        if risk_level == RiskLevel.CRITICAL or risk_level == RiskLevel.HIGH:
            decision = Decision.REJECT
        elif risk_level == RiskLevel.MEDIUM:
            decision = Decision.REVIEW
        else:
            decision = Decision.APPROVE
        
        # Apply additional business rules
        if additional_rules:
            decision = self._apply_additional_rules(
                decision, fraud_probability, transaction_amount, additional_rules
            )
        
        # Amount-based rules (optional)
        if transaction_amount:
            decision = self._apply_amount_rules(decision, transaction_amount, fraud_probability)
        
        return decision
    
    def _apply_amount_rules(self, decision: Decision, amount: float, 
                           fraud_prob: float) -> Decision:
        """
        Apply transaction amount-based business rules.
        
        Args:
            decision (Decision): Current decision.
            amount (float): Transaction amount.
            fraud_prob (float): Fraud probability.
            
        Returns:
            Decision: Modified decision if rules apply.
        """
        # High-value transactions: Be more conservative
        HIGH_VALUE_THRESHOLD = 1000000  # 1M COP
        VERY_HIGH_VALUE = 5000000  # 5M COP
        
        if amount >= VERY_HIGH_VALUE:
            # Very high amounts always go to review even if low risk
            if decision == Decision.APPROVE and fraud_prob > 0.1:
                logger.info(f"Very high amount ({amount}) - escalating to REVIEW")
                return Decision.REVIEW
        
        if amount >= HIGH_VALUE_THRESHOLD:
            # High amounts: lower threshold for review
            if decision == Decision.APPROVE and fraud_prob > 0.2:
                logger.info(f"High amount ({amount}) with moderate risk - escalating to REVIEW")
                return Decision.REVIEW
        
        return decision
    
    def _apply_additional_rules(self, decision: Decision, fraud_prob: float,
                               amount: Optional[float], rules: Dict) -> Decision:
        """
        Apply custom business rules.
        
        Args:
            decision (Decision): Current decision.
            fraud_prob (float): Fraud probability.
            amount (float): Transaction amount.
            rules (Dict): Custom rules to apply.
            
        Returns:
            Decision: Modified decision.
        """
        # Example: First-time merchant rule
        if rules.get('is_new_merchant', False) and fraud_prob > 0.5:
            logger.info("New merchant with high risk - escalating to REVIEW")
            return Decision.REVIEW
        
        # Example: Velocity check
        if rules.get('high_velocity', False) and fraud_prob > 0.4:
            logger.info("High velocity transaction - escalating to REVIEW")
            return Decision.REVIEW
        
        # Example: Geographic mismatch
        if rules.get('geographic_mismatch', False) and fraud_prob > 0.3:
            logger.info("Geographic mismatch detected - escalating to REVIEW")
            return Decision.REVIEW
        
        return decision
    
    def make_decision_with_explanation(self, fraud_probability: float,
                                      transaction_data: Optional[Dict] = None) -> Dict:
        """
        Make decision with detailed explanation.
        
        Args:
            fraud_probability (float): Fraud probability score.
            transaction_data (Dict, optional): Transaction data for additional context.
            
        Returns:
            Dict: Decision result with explanation.
        """
        transaction_data = transaction_data or {}
        amount = transaction_data.get('Valor') or transaction_data.get('amount')
        additional_rules = transaction_data.get('additional_rules', {})
        
        risk_level = self.classify_risk(fraud_probability)
        decision = self.make_decision(fraud_probability, amount, additional_rules)
        
        # Build explanation
        explanation = self._build_explanation(
            fraud_probability, risk_level, decision, amount, additional_rules
        )
        
        result = {
            'decision': decision.value,
            'risk_level': risk_level.value,
            'fraud_probability': fraud_probability,
            'explanation': explanation,
            'confidence': self._calculate_confidence(fraud_probability, risk_level),
            'recommended_action': self._get_recommended_action(decision, risk_level)
        }
        
        if amount:
            result['transaction_amount'] = amount
        
        return result
    
    def _build_explanation(self, fraud_prob: float, risk_level: RiskLevel,
                          decision: Decision, amount: Optional[float],
                          additional_rules: Dict) -> str:
        """Build human-readable explanation for the decision."""
        explanations = []
        
        # Risk level explanation
        if risk_level == RiskLevel.CRITICAL:
            explanations.append(f"CRITICAL RISK: Fraud probability {fraud_prob:.1%} exceeds critical threshold ({self.thresholds.critical_risk:.1%})")
        elif risk_level == RiskLevel.HIGH:
            explanations.append(f"HIGH RISK: Fraud probability {fraud_prob:.1%} exceeds high risk threshold ({self.thresholds.high_risk:.1%})")
        elif risk_level == RiskLevel.MEDIUM:
            explanations.append(f"MEDIUM RISK: Fraud probability {fraud_prob:.1%} is in the review range")
        else:
            explanations.append(f"LOW RISK: Fraud probability {fraud_prob:.1%} is below threshold ({self.thresholds.low_risk:.1%})")
        
        # Amount-based explanation
        if amount:
            if amount >= 5000000:
                explanations.append(f"Very high transaction amount (${amount:,.0f} COP)")
            elif amount >= 1000000:
                explanations.append(f"High transaction amount (${amount:,.0f} COP)")
        
        # Additional rules explanation
        if additional_rules.get('is_new_merchant'):
            explanations.append("Transaction from new/unverified merchant")
        if additional_rules.get('high_velocity'):
            explanations.append("High velocity pattern detected")
        if additional_rules.get('geographic_mismatch'):
            explanations.append("Geographic location mismatch detected")
        
        return " | ".join(explanations)
    
    def _calculate_confidence(self, fraud_prob: float, risk_level: RiskLevel) -> float:
        """
        Calculate confidence in the decision.
        
        Higher confidence when fraud_prob is far from thresholds.
        """
        if risk_level == RiskLevel.LOW:
            # Confidence is high if probability is well below threshold
            confidence = 1.0 - (fraud_prob / self.thresholds.low_risk)
        elif risk_level == RiskLevel.HIGH or risk_level == RiskLevel.CRITICAL:
            # Confidence is high if probability is well above threshold
            confidence = (fraud_prob - self.thresholds.high_risk) / (1.0 - self.thresholds.high_risk)
        else:
            # Medium risk - lower confidence as it's in the uncertain zone
            distance_from_low = abs(fraud_prob - self.thresholds.low_risk)
            distance_from_high = abs(fraud_prob - self.thresholds.high_risk)
            confidence = 1.0 - min(distance_from_low, distance_from_high) / (
                self.thresholds.high_risk - self.thresholds.low_risk
            )
        
        return max(0.0, min(1.0, confidence))
    
    def _get_recommended_action(self, decision: Decision, risk_level: RiskLevel) -> str:
        """Get recommended action text for operators."""
        if decision == Decision.APPROVE:
            return "Automatically approve transaction and process payment"
        elif decision == Decision.REJECT:
            if risk_level == RiskLevel.CRITICAL:
                return "BLOCK transaction immediately and flag account for investigation"
            else:
                return "Reject transaction and notify customer with fraud prevention message"
        else:  # REVIEW
            return "Route to fraud analyst for manual review within 15 minutes"
    
    def batch_decisions(self, predictions: List[Dict]) -> List[Dict]:
        """
        Make decisions for a batch of predictions.
        
        Args:
            predictions (List[Dict]): List of prediction results from FraudPredictor.
            
        Returns:
            List[Dict]: List of decisions with explanations.
        """
        results = []
        for pred in predictions:
            fraud_prob = pred['fraud_probability']
            transaction_data = {
                'Valor': pred.get('transaction_amount'),
                'additional_rules': pred.get('additional_rules', {})
            }
            
            decision_result = self.make_decision_with_explanation(fraud_prob, transaction_data)
            decision_result['transaction_id'] = pred['transaction_id']
            
            results.append(decision_result)
        
        return results
    
    def get_statistics(self, decisions: List[Dict]) -> Dict:
        """
        Calculate statistics for a batch of decisions.
        
        Args:
            decisions (List[Dict]): List of decision results.
            
        Returns:
            Dict: Statistics summary.
        """
        total = len(decisions)
        if total == 0:
            return {}
        
        approved = sum(1 for d in decisions if d['decision'] == Decision.APPROVE.value)
        reviewed = sum(1 for d in decisions if d['decision'] == Decision.REVIEW.value)
        rejected = sum(1 for d in decisions if d['decision'] == Decision.REJECT.value)
        
        avg_fraud_prob = sum(d['fraud_probability'] for d in decisions) / total
        avg_confidence = sum(d['confidence'] for d in decisions) / total
        
        return {
            'total_transactions': total,
            'approved': approved,
            'approved_pct': approved / total * 100,
            'reviewed': reviewed,
            'reviewed_pct': reviewed / total * 100,
            'rejected': rejected,
            'rejected_pct': rejected / total * 100,
            'avg_fraud_probability': avg_fraud_prob,
            'avg_confidence': avg_confidence
        }


if __name__ == '__main__':
    # Example usage
    print("=" * 80)
    print("DECISION ENGINE - TEST")
    print("=" * 80)
    
    # Initialize engine
    engine = DecisionEngine()
    
    # Test cases
    test_cases = [
        {'fraud_prob': 0.05, 'amount': 50000, 'desc': 'Low risk, small amount'},
        {'fraud_prob': 0.25, 'amount': 100000, 'desc': 'Low risk, normal amount'},
        {'fraud_prob': 0.50, 'amount': 500000, 'desc': 'Medium risk, medium amount'},
        {'fraud_prob': 0.75, 'amount': 1000000, 'desc': 'High risk, high amount'},
        {'fraud_prob': 0.95, 'amount': 5000000, 'desc': 'Critical risk, very high amount'},
    ]
    
    print("\nTest Cases:")
    print("-" * 80)
    
    decisions = []
    for case in test_cases:
        transaction_data = {'Valor': case['amount']}
        result = engine.make_decision_with_explanation(case['fraud_prob'], transaction_data)
        
        print(f"\n{case['desc']}")
        print(f"  Fraud Probability: {case['fraud_prob']:.2%}")
        print(f"  Amount: ${case['amount']:,.0f} COP")
        print(f"  Decision: {result['decision']}")
        print(f"  Risk Level: {result['risk_level']}")
        print(f"  Confidence: {result['confidence']:.2%}")
        print(f"  Explanation: {result['explanation']}")
        print(f"  Action: {result['recommended_action']}")
        
        decisions.append(result)
    
    # Statistics
    print("\n" + "=" * 80)
    print("BATCH STATISTICS")
    print("=" * 80)
    
    stats = engine.get_statistics(decisions)
    print(f"\nTotal Transactions: {stats['total_transactions']}")
    print(f"Approved: {stats['approved']} ({stats['approved_pct']:.1f}%)")
    print(f"Reviewed: {stats['reviewed']} ({stats['reviewed_pct']:.1f}%)")
    print(f"Rejected: {stats['rejected']} ({stats['rejected_pct']:.1f}%)")
    print(f"Avg Fraud Probability: {stats['avg_fraud_probability']:.2%}")
    print(f"Avg Confidence: {stats['avg_confidence']:.2%}")
    
    print("\n" + "=" * 80)
    print("Test completed successfully!")
